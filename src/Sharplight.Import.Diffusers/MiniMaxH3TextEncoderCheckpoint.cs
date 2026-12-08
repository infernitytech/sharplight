using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// MiniMax H3's text encoder as one file: Qwen3-VL-32B's language model cut after the layer the transformer conditions on (50 of 64),
/// without the final norm and the LM head, in transformers' names (<c>model.embed_tokens.weight</c>, <c>model.layers.N.*</c>; the vision
/// tower as <c>visual.*</c>) — ComfyUI's <c>qwen3vl_32b_minimax_h3_*.safetensors</c> and unsloth's <c>qwen3vl_32b_minimax_h3-Q2_K_M.gguf</c> /
/// <c>-Q4_K_M.gguf</c>, GGUF files without any key / value metadata. It opens as a canonical <c>decoder</c> source: the hyper-parameters
/// from the tensor shapes, the rest (rotary base, norm epsilon, M-RoPE sections, special tokens) Qwen3-VL's, and the tokenizer the
/// embedded Qwen3-VL vocabulary (<see cref="Qwen3VlVocabulary"/>), since the files carry none.
/// </summary>
/// <remarks>
/// Only the language model is mapped. The vision tower (<c>visual.*</c>), which presents keyframes and reference pictures to the encoder,
/// stays in the file unread: its head count and DeepStack layers are not told by its shapes, and the encoder path has no image rows yet.
/// </remarks>
internal static partial class MiniMaxH3TextEncoderCheckpoint
{
    /// <summary>The kind <see cref="SingleFileCheckpoint.Kind"/> reports for such a file.</summary>
    public const string Kind = "minimax_h3_text_encoder";

    private const string Embedding = "model.embed_tokens.weight";
    private const string LayerPrefix = "model.layers.";

    // Qwen3-VL's constants (every size): rotary base, RMS norm epsilon, interleaved M-RoPE sections of a 128-wide head, special tokens.
    private const double RopeTheta = 5_000_000;
    private const double NormEpsilon = 1e-6;
    private const int ReferenceHalfHeadDim = 64;
    private const int ReferenceAxisSection = 20;
    private const int EndOfText = 151643;
    private const int EndOfTurn = 151645;

    [GeneratedRegex(@"^model\.layers\.(\d+)\.")]
    private static partial Regex LayerName();

    /// <summary>
    /// Whether the tensor names are a Qwen3 / Qwen3-VL language model without its final norm and LM head (a stack cut for its hidden states)
    /// and the file is a stand-alone one: a GGUF file without metadata, or a safetensors file without a <c>config.json</c> beside it
    /// (so a shard of a Hugging Face checkpoint is never taken for one).
    /// </summary>
    /// <param name="path">The file.</param>
    /// <param name="names">Its tensor names.</param>
    public static bool Matches(string path, IReadOnlyCollection<string> names)
    {
        if (!names.Contains(Embedding) || !names.Contains(LayerPrefix + "0.self_attn.q_norm.weight") || !names.Contains(LayerPrefix + "0.self_attn.q_proj.weight")
            || names.Contains("model.norm.weight") || names.Contains("lm_head.weight"))
        {
            return false;
        }

        if (CheckpointTensors.IsGguf(path))
        {
            using var gguf = GgufFile.OpenHeader(path);
            return !gguf.Metadata.ContainsKey("general.architecture");
        }

        return Path.GetDirectoryName(Path.GetFullPath(path)) is not { } folder || !File.Exists(Path.Combine(folder, "config.json"));
    }

    /// <summary>Whether a file is such a text encoder (<see cref="Matches"/> over its tensor names); false for unreadable files.</summary>
    /// <param name="path">The file.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static bool IsFile(string path, TorchCheckpointOptions? torch) => SingleFileCheckpoint.Kind(path, torch) == Kind;

    /// <summary>Opens the file as a canonical <c>decoder</c> source with the embedded Qwen3-VL tokenizer.</summary>
    /// <param name="path">The file.</param>
    /// <param name="torch">The configured pickle limits for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static ModelSource Open(string path, TorchCheckpointOptions? torch)
    {
        var tensors = new CheckpointTensors(torch);
        try
        {
            tensors.Add(path);
            var text = tensors.Tensors
                .Where(t => t.Key.StartsWith("model.", StringComparison.Ordinal))
                .ToDictionary(t => t.Key, t => t.Value, StringComparer.Ordinal);
            using var config = HfConfig.Parse(ConfigJson(text), Path.Combine(AppContext.BaseDirectory, "minimax-h3-text-encoder"));
            var metadata = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = "decoder",
                [CanonicalKeys.Name] = Path.GetFileNameWithoutExtension(path),
                [CanonicalKeys.SourceArchitecture] = "qwen3_vl_text",
            };
            var mapping = new Qwen3VlHfMapping();
            foreach (var (key, value) in mapping.MapHyperParameters(config, HuggingFaceImportOptions.Default))
            {
                metadata[key] = value;
            }

            Qwen3VlVocabulary.WriteTo(metadata, config);
            var weights = DecoderHfMapping.MapWeightViews(config, text);
            return new ModelSource
            {
                Format = CheckpointTensors.IsGguf(path) ? "gguf" : "safetensors",
                Architecture = mapping.Architecture,
                Metadata = metadata,
                Weights = weights,
                OwnedResources = tensors.Resources,
                Path = path,
            };
        }
        catch
        {
            tensors.DisposeAll();
            throw;
        }
    }

    /// <summary>A transformers <c>qwen3_vl_text</c> configuration for the stack, its sizes read from the tensor shapes.</summary>
    private static string ConfigJson(IReadOnlyDictionary<string, WeightInfo> text)
    {
        var embedding = text[Embedding].Shape;
        int headDim = (int)text[LayerPrefix + "0.self_attn.q_norm.weight"].Shape[0].Fixed;
        int layers = text.Keys.Select(name => LayerName().Match(name)).Where(m => m.Success)
            .Select(m => int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture)).Max() + 1;
        // Qwen3-VL's [24, 20, 20] for a 128-wide head, scaled to other head widths (the time axis takes the rest).
        int half = headDim / 2;
        int axis = half * ReferenceAxisSection / ReferenceHalfHeadDim;
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteString("model_type", "qwen3_vl_text");
            json.WriteNumber("vocab_size", embedding[0].Fixed);
            json.WriteNumber("hidden_size", embedding[1].Fixed);
            json.WriteNumber("intermediate_size", text[LayerPrefix + "0.mlp.gate_proj.weight"].Shape[0].Fixed);
            json.WriteNumber("num_hidden_layers", layers);
            json.WriteNumber("head_dim", headDim);
            json.WriteNumber("num_attention_heads", text[LayerPrefix + "0.self_attn.q_proj.weight"].Shape[0].Fixed / headDim);
            json.WriteNumber("num_key_value_heads", text[LayerPrefix + "0.self_attn.k_proj.weight"].Shape[0].Fixed / headDim);
            json.WriteNumber("rms_norm_eps", NormEpsilon);
            json.WriteNumber("rope_theta", RopeTheta);
            json.WriteStartObject("rope_scaling");
            json.WriteString("rope_type", "default");
            json.WriteStartArray("mrope_section");
            json.WriteNumberValue(half - 2 * axis);
            json.WriteNumberValue(axis);
            json.WriteNumberValue(axis);
            json.WriteEndArray();
            json.WriteBoolean("mrope_interleaved", true);
            json.WriteEndObject();
            json.WriteString("hidden_act", "silu");
            json.WriteBoolean("attention_bias", false);
            json.WriteBoolean("tie_word_embeddings", false);
            json.WriteNumber("bos_token_id", EndOfText);
            json.WriteNumber("eos_token_id", EndOfTurn);
            json.WriteEndObject();
        }

        return System.Text.Encoding.UTF8.GetString(stream.ToArray());
    }
}
