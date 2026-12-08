using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The audio towers of Hugging Face Gemma 4 checkpoints (#2154) → the canonical audio vocabulary of <c>Sharplight.Architectures.AudioTowerParameters</c>,
/// with the same keys and weights as the GGUF mmproj of the same checkpoint (<c>ClipGgufMapping.AudioKeys</c>):
/// <list type="bullet">
/// <item><c>gemma4</c> (<c>audio_config.model_type</c> <c>gemma4_audio</c>: E2B, E4B) is the <c>gemma4-conformer</c> tower (llama.cpp's <c>gemma4a</c>):
/// <c>model.audio_tower.*</c> (<c>Gemma4AudioModel</c>: the two subsampling convolutions with their LayerNorms and <c>input_proj_linear</c>, conformer
/// blocks of two half-step FFNs, chunked attention with <c>per_dim_scale</c> and <c>relative_k_proj</c>, the light convolution module, clippable linears
/// with scalar <c>input_min</c> / <c>input_max</c> / <c>output_min</c> / <c>output_max</c> bounds; <c>output_proj</c>) and
/// <c>model.embed_audio.embedding_projection</c> (after a weightless RMS norm). <c>per_dim_scale</c> is stored as softplus(<c>per_dim_scale</c>), as
/// llama.cpp's converter does. Unlike llama.cpp's GGUF names (whose converter swaps the convolution module's two norms), transformers' names say
/// what they are: <c>lconv1d.pre_layer_norm</c> is the module's input norm, <c>lconv1d.conv_norm</c> the norm after the depthwise convolution, whose
/// kernel [C, 1, K] is already Conv1d's.</item>
/// <item><c>gemma4_unified</c> (<c>gemma4_unified_audio</c>: 12B) is the encoder-free <c>waveform-frames</c> tower (llama.cpp's <c>gemma4ua</c>):
/// <c>model.embed_audio.embedding_projection</c> [text width, samples per frame] over frames of <c>audio_samples_per_token</c> samples.</item>
/// </list>
/// </summary>
internal static partial class Gemma4AudioHfMapping
{
    private const string TowerPrefix = "model.audio_tower.";
    private const string Projection = "model.embed_audio.embedding_projection.weight";

    [GeneratedRegex(@"^layers\.(\d+)\.(.+)$")]
    private static partial Regex TowerLayer();

    [GeneratedRegex(@"^subsample_conv_projection\.layer(\d+)\.(conv|norm)\.(weight|bias)$")]
    private static partial Regex Stem();

    /// <summary>Per-layer linears and norms of <c>Gemma4AudioLayer</c>, HF stem (without <c>.linear.weight</c> / <c>.weight</c>) → canonical stem.</summary>
    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["feed_forward1.pre_layer_norm"] = "mlp.norm",
        ["feed_forward1.ffw_layer_1"] = "mlp.up",
        ["feed_forward1.ffw_layer_2"] = "mlp.down",
        ["feed_forward1.post_layer_norm"] = "mlp.post_norm",
        ["norm_pre_attn"] = "attention.norm",
        ["self_attn.q_proj"] = "attention.q",
        ["self_attn.k_proj"] = "attention.k",
        ["self_attn.v_proj"] = "attention.v",
        ["self_attn.post"] = "attention.o",
        ["self_attn.relative_k_proj"] = "attention.relative_k",
        ["norm_post_attn"] = "attention.post_norm",
        ["lconv1d.pre_layer_norm"] = "conv.norm",
        ["lconv1d.linear_start"] = "conv.pointwise1",
        ["lconv1d.depthwise_conv1d"] = "conv.depthwise",
        ["lconv1d.conv_norm"] = "conv.depthwise_norm",
        ["lconv1d.linear_end"] = "conv.pointwise2",
        ["feed_forward2.pre_layer_norm"] = "mlp2.norm",
        ["feed_forward2.ffw_layer_1"] = "mlp2.up",
        ["feed_forward2.ffw_layer_2"] = "mlp2.down",
        ["feed_forward2.post_layer_norm"] = "mlp2.post_norm",
        ["norm_out"] = "output_norm",
    };

    /// <summary>The clamp bounds of a clippable linear.</summary>
    private static readonly string[] s_clamps = ["input_min", "input_max", "output_min", "output_max"];

    /// <summary>The checkpoint's <c>audio_config</c> when it is a Gemma 4 tower (<c>gemma4_audio</c> or <c>gemma4_unified_audio</c>), else null.</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static JsonElement? AudioConfig(HfConfig c)
        => c.Root.TryGetProperty("audio_config", out var ac) && ac.ValueKind == JsonValueKind.Object
            && ac.StringOrNull("model_type") is "gemma4_audio" or "gemma4_unified_audio" ? ac : null;

    /// <summary>Whether the checkpoint has a Gemma 4 audio tower.</summary>
    /// <param name="c">The checkpoint's config.</param>
    public static bool HasTower(HfConfig c) => AudioConfig(c) is not null;

    private static bool IsUnified(JsonElement ac) => ac.StringOrNull("model_type") == "gemma4_unified_audio";

    /// <summary>Whether <paramref name="name"/> belongs to the audio tower or its projection.</summary>
    /// <param name="name">The checkpoint's tensor name.</param>
    public static bool IsAudioTensor(string name)
        => name.StartsWith(TowerPrefix, StringComparison.Ordinal) || name.StartsWith("model.embed_audio.", StringComparison.Ordinal);

    /// <summary>Adds <c>{architecture}.audio.*</c>.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="md">Receives the entries.</param>
    /// <param name="architecture">The text architecture the tower belongs to.</param>
    /// <exception cref="InvalidDataException">A required key is missing.</exception>
    /// <exception cref="NotSupportedException">The tower uses a setting the canonical tower does not support.</exception>
    public static void AddAudioHyperParameters(HfConfig c, IDictionary<string, object> md, string architecture)
    {
        var ac = AudioConfig(c) ?? throw new InvalidDataException("gemma4: config.json has no Gemma 4 audio_config.");
        string a = architecture + ".audio.";
        var features = FeatureExtractor(c.Directory);
        if (IsUnified(ac))
        {
            // gemma4ua: frames of audio_samples_per_token samples (40 ms at 16 kHz), a weightless RMS norm and the projection.
            md[a + "tower"] = "waveform-frames";
            md[a + "hidden_size"] = ac.IntOrNull("audio_samples_per_token") ?? ac.IntOrNull("audio_embed_dim") ?? Required(ac, "hidden_size");
        }
        else
        {
            // The canonical conformer is llama.cpp's gemma4a graph: 12-row attention blocks seeing the previous block (context 13 = 12 past + self,
            // nothing ahead), logits soft-capped at 50, half-step FFNs with SiLU.
            Expect(ac, "attention_chunk_size", 12);
            Expect(ac, "attention_context_left", 13);
            Expect(ac, "attention_context_right", 0);
            if (ac.Double("attention_logit_cap", 50.0) != 50.0)
            {
                throw new NotSupportedException($"gemma4: audio_config.attention_logit_cap {ac.Double("attention_logit_cap", 50.0)} is not supported (50).");
            }

            if (ac.Double("residual_weight", 0.5) != 0.5)
            {
                throw new NotSupportedException($"gemma4: audio_config.residual_weight {ac.Double("residual_weight", 0.5)} is not supported (0.5).");
            }

            if (ac.String("hidden_act", "silu") != "silu")
            {
                throw new NotSupportedException($"gemma4: audio_config.hidden_act '{ac.String("hidden_act", "silu")}' is not supported (silu).");
            }

            md[a + "tower"] = "gemma4-conformer";
            md[a + "layer_count"] = Required(ac, "num_hidden_layers");
            md[a + "hidden_size"] = Required(ac, "hidden_size");
            md[a + "head_count"] = Required(ac, "num_attention_heads");
            md[a + "mel_bins"] = ac.IntOrNull("input_feat_size") ?? features?.IntOrNull("feature_size") ?? 128;
        }

        // As the mmproj path: llama.cpp hard-codes eps 1e-6 for both towers (also transformers' rms_norm_eps of the released configs).
        md[a + "norm_eps"] = 1e-6f;
        md[a + "sample_rate"] = features?.IntOrNull("sampling_rate") ?? 16000;
        md[a + "chat.begin_token"] = "<|audio>";
        md[a + "chat.row_token"] = "<|audio|>";
        md[a + "chat.end_token"] = "<audio|>";
        md[a + "chat.marker"] = "<|audio|>";
        md[a + "chat.causal"] = true;
    }

    /// <summary>Maps one tower or projection tensor; null when it has no canonical counterpart.</summary>
    /// <param name="c">The checkpoint's config.</param>
    /// <param name="name">The checkpoint's tensor name.</param>
    /// <param name="w">The tensor.</param>
    /// <param name="mlxLayout">
    /// Whether the tensor comes from mlx-vlm's layout (#2280), whose convolution kernels are channel-last: the depthwise kernel [C, K, 1] and the
    /// subsampling kernels [out, kh, kw, in] (MLX's), here turned back into torch's [C, 1, K] / [out, in, kh, kw].
    /// </param>
    public static WeightInfo? MapAudioTensor(HfConfig c, string name, WeightInfo w, bool mlxLayout = false)
    {
        var ac = AudioConfig(c) ?? throw new InvalidDataException("gemma4: config.json has no Gemma 4 audio_config.");
        if (name == Projection)
        {
            return WeightTransforms.Plain(w, "audio.projector.weight");
        }

        if (!HfNames.TryStripPrefix(name, TowerPrefix, out string tower) || IsUnified(ac))
        {
            return null;
        }

        switch (tower)
        {
            case "subsample_conv_projection.input_proj_linear.weight":
                return WeightTransforms.Plain(w, "audio.conv_out.weight");
            case "subsample_conv_projection.input_proj_linear.bias":
                return WeightTransforms.Plain(w, "audio.conv_out.bias");
            case "output_proj.weight":
                return WeightTransforms.Plain(w, "audio.output_proj.weight");
            case "output_proj.bias":
                return WeightTransforms.Plain(w, "audio.output_proj.bias");
        }

        if (Stem().Match(tower) is { Success: true } stem)
        {
            string part = stem.Groups[2].Value == "norm" ? "norm." : "";
            string target = $"audio.conv.{stem.Groups[1].Value}.{part}{stem.Groups[3].Value}";
            if (mlxLayout && part == "" && w.Shape.Rank == 4)
            {
                // [out, kh, kw, in] → [out, in, kh, kw]: each output row's (kh, kw, in) taps as (in, kh, kw).
                long o = w.Shape[0].Fixed, kh = w.Shape[1].Fixed, kw = w.Shape[2].Fixed, i = w.Shape[3].Fixed;
                return w.As(w.Name, new Shape(o, kh * kw * i)).TransposeRowBlocks(target, kh * kw, i).As(target, new Shape(o, i, kh, kw));
            }

            return WeightTransforms.Plain(w, target);
        }

        if (TowerLayer().Match(tower) is not { Success: true } m)
        {
            return null;
        }

        string prefix = $"audio.layers.{m.Groups[1].Value}.";
        string suffix = m.Groups[2].Value;
        if (suffix is "self_attn.per_dim_scale" or "self_attn.per_dim_key_scale")
        {
            // transformers scales by softplus(per_dim_scale); the canonical tower (as the mmproj) multiplies by the stored value.
            string target = prefix + (suffix.EndsWith("key_scale", StringComparison.Ordinal) ? "attention.k_scale" : "attention.q_scale");
            return WeightValues.ToF32(w, target, map: static v => v > 20f ? v : MathF.Log(1f + MathF.Exp(v)));
        }

        if (mlxLayout && suffix == "lconv1d.depthwise_conv1d.weight" && w.Shape.Rank == 3 && w.Shape[2].Fixed == 1)
        {
            // MLX's depthwise kernel [C, K, 1] holds the same values as torch's [C, 1, K].
            return w.As(prefix + "conv.depthwise.weight", new Shape(w.Shape[0].Fixed, 1, w.Shape[1].Fixed));
        }

        foreach (var (hf, canonical) in s_layer)
        {
            if (suffix == hf + ".weight" || suffix == hf + ".linear.weight")
            {
                return WeightTransforms.Plain(w, prefix + canonical + ".weight");
            }

            if (suffix == hf + ".bias" || suffix == hf + ".linear.bias")
            {
                return WeightTransforms.Plain(w, prefix + canonical + ".bias");
            }

            foreach (string clamp in s_clamps)
            {
                if (suffix == hf + "." + clamp)
                {
                    // Scalar bounds as the mmproj's one-element tensors.
                    return w.As(prefix + canonical + "." + clamp, new Shape(1));
                }
            }
        }

        return null;
    }

    private static void Expect(JsonElement ac, string key, int expected)
    {
        if (ac.IntOrNull(key) is { } value && value != expected)
        {
            throw new NotSupportedException($"gemma4: audio_config.{key} {value} is not supported ({expected}).");
        }
    }

    private static int Required(JsonElement ac, string key)
        => ac.IntOrNull(key) ?? throw new InvalidDataException($"gemma4: config.json audio_config.{key} is missing.");

    /// <summary><c>processor_config.json</c>'s <c>feature_extractor</c>, or null.</summary>
    private static JsonElement? FeatureExtractor(string directory)
    {
        string path = Path.Combine(directory, "processor_config.json");
        if (!File.Exists(path))
        {
            return null;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true });
        return doc.RootElement.TryGetProperty("feature_extractor", out var fe) && fe.ValueKind == JsonValueKind.Object ? fe.Clone() : null;
    }
}
