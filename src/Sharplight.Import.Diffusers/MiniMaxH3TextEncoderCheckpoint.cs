using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Gguf;
using Sharplight.Import.HuggingFace;
using Sharplight.Import.PyTorch;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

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
/// The vision tower (<c>visual.*</c>, Qwen3-VL's, which presents keyframes and reference pictures to the encoder) is mapped too, as the
/// <c>decoder.vision.*</c> tower of a Qwen3-VL checkpoint (<see cref="QwenVisionHfMapping"/>): depth, widths, patch, temporal patch, merge
/// size and position-grid size from its shapes; its head count and the tower layers feeding the DeepStack mergers are not in the shapes
/// and are Qwen3-VL's for the depths Qwen3-VL releases (<see cref="KnownTowers"/>; any other depth is refused); the image processor is
/// Qwen3-VL's (mean / std 0.5, 65,536 … 16,777,216 pixels, torchvision's bicubic resize of transformers' fast processor).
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

    // Qwen3-VL's image processor (preprocessor_config.json of every Qwen3-VL release): size.shortest_edge / longest_edge.
    private const long MinPixels = 65_536;
    private const long MaxPixels = 16_777_216;

    private const string VisionPrefix = "visual.";
    private const string PatchEmbedding = "visual.patch_embed.proj.weight";

    /// <summary>
    /// What Qwen3-VL's vision towers do not tell by their shapes, by depth: the head count and the tower layers whose outputs feed the
    /// DeepStack mergers (vision_config of Qwen3-VL-2B / 4B: depth 24; 8B / 32B / 30B-A3B / 235B-A22B: depth 27, MiniMax H3's Qwen3-VL-32B).
    /// </summary>
    internal static readonly IReadOnlyDictionary<int, (int Heads, int[] DeepstackLayers)> KnownTowers = new Dictionary<int, (int, int[])>
    {
        [24] = (16, [5, 11, 17]),
        [27] = (16, [8, 16, 24]),
    };

    [GeneratedRegex(@"^model\.layers\.(\d+)\.")]
    private static partial Regex LayerName();

    [GeneratedRegex(@"^visual\.blocks\.(\d+)\.")]
    private static partial Regex VisionBlockName();

    [GeneratedRegex(@"^visual\.deepstack_merger_list\.(\d+)\.")]
    private static partial Regex DeepstackMergerName();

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
            var visual = tensors.Tensors
                .Where(t => t.Key.StartsWith(VisionPrefix, StringComparison.Ordinal))
                .ToDictionary(t => t.Key, t => t.Value, StringComparer.Ordinal);
            using var config = HfConfig.Parse(ConfigJson(text, visual), Qwen3VlVocabulary.NoFolder);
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
            var weights = new Dictionary<string, WeightInfo>(DecoderHfMapping.MapWeightViews(config, text), StringComparer.Ordinal);
            if (visual.Count > 0)
            {
                AddVision(config, visual, metadata, weights, mapping.Architecture + ".vision.");
            }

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

    /// <summary>The tower's weights and the image processor's keys (which the file does not carry: Qwen3-VL's).</summary>
    private static void AddVision(HfConfig config, Dictionary<string, WeightInfo> visual, Dictionary<string, object> metadata,
        Dictionary<string, WeightInfo> weights, string prefix)
    {
        metadata[prefix + "image_mean"] = new[] { 0.5f, 0.5f, 0.5f };
        metadata[prefix + "image_std"] = new[] { 0.5f, 0.5f, 0.5f };
        metadata[prefix + "min_pixels"] = MinPixels;
        metadata[prefix + "max_pixels"] = MaxPixels;
        metadata[prefix + "resize.arithmetic"] = VisionParameters.TorchvisionResizeArithmetic;
        // The GGUF holds at most 4 dimensions: its patch embedding [hidden, 3, 2, 16, 16] comes folded to [3 · hidden, 2, 16, 16]. As
        // [hidden, rest] (the bias's length rows) both forms are the canonical flat kernel.
        var patch = visual[PatchEmbedding];
        long hidden = visual["visual.patch_embed.proj.bias"].Shape[0].Fixed;
        visual[PatchEmbedding] = patch.As(patch.Name, new Shape(hidden, patch.Shape.Elements() / hidden));
        foreach (var (name, tensor) in visual)
        {
            if (QwenVisionHfMapping.MapVisionTensor(config, name, tensor) is { } w)
            {
                weights[w.Name] = w;
            }
        }
    }

    /// <summary>
    /// The <c>vision_config</c> of the tower, its sizes read from the tensor shapes and the rest Qwen3-VL's (<see cref="KnownTowers"/>).
    /// </summary>
    /// <exception cref="NotSupportedException">The tower's depth is none of Qwen3-VL's, or its DeepStack mergers do not match it.</exception>
    private static void WriteVisionConfig(Utf8JsonWriter json, IReadOnlyDictionary<string, WeightInfo> visual)
    {
        int depth = visual.Keys.Select(name => VisionBlockName().Match(name)).Where(m => m.Success)
            .Select(m => int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture)).DefaultIfEmpty(-1).Max() + 1;
        int mergers = visual.Keys.Select(name => DeepstackMergerName().Match(name)).Where(m => m.Success)
            .Select(m => m.Groups[1].Value).Distinct(StringComparer.Ordinal).Count();
        if (!KnownTowers.TryGetValue(depth, out var known) || known.DeepstackLayers.Length != mergers)
        {
            throw new NotSupportedException($"The text encoder's vision tower has {depth} blocks and {mergers} DeepStack mergers; its head count and DeepStack layers "
                + $"are not in the file and are known only for Qwen3-VL's towers ({string.Join(", ", KnownTowers.Select(t => $"{t.Key} blocks, {t.Value.DeepstackLayers.Length} mergers"))}).");
        }

        // Patch embedding [hidden, channels, temporal patch, patch, patch] (the GGUF's [channels · hidden, temporal patch, patch, patch]).
        var patch = visual[PatchEmbedding].Shape;
        long hidden = visual["visual.patch_embed.proj.bias"].Shape[0].Fixed;
        long patchSize = patch[-1].Fixed;
        long temporal = patch[-3].Fixed;
        long channels = patch.Elements() / (hidden * temporal * patchSize * patchSize);
        long mergeUnit = visual["visual.merger.linear_fc1.weight"].Shape[-1].Fixed / hidden;
        int merge = (int)Math.Round(Math.Sqrt(mergeUnit));
        json.WriteStartObject("vision_config");
        json.WriteNumber("depth", depth);
        json.WriteNumber("hidden_size", hidden);
        json.WriteNumber("intermediate_size", visual["visual.blocks.0.mlp.linear_fc1.weight"].Shape[0].Fixed);
        json.WriteNumber("num_heads", known.Heads);
        json.WriteNumber("out_hidden_size", visual["visual.merger.linear_fc2.weight"].Shape[0].Fixed);
        json.WriteNumber("in_channels", channels);
        json.WriteNumber("patch_size", patchSize);
        json.WriteNumber("temporal_patch_size", temporal);
        json.WriteNumber("spatial_merge_size", merge);
        json.WriteNumber("num_position_embeddings", visual["visual.pos_embed.weight"].Shape[0].Fixed);
        json.WriteString("hidden_act", "gelu_pytorch_tanh");
        json.WriteStartArray("deepstack_visual_indexes");
        foreach (int layer in known.DeepstackLayers)
        {
            json.WriteNumberValue(layer);
        }

        json.WriteEndArray();
        json.WriteEndObject();
    }

    /// <summary>A transformers <c>qwen3_vl_text</c> configuration for the stack (with the tower's <c>vision_config</c>), its sizes read from the tensor shapes.</summary>
    private static string ConfigJson(IReadOnlyDictionary<string, WeightInfo> text, IReadOnlyDictionary<string, WeightInfo> visual)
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
            if (visual.Count > 0)
            {
                WriteVisionConfig(json, visual);
            }

            json.WriteEndObject();
        }

        return System.Text.Encoding.UTF8.GetString(stream.ToArray());
    }
}
