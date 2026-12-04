using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The perceiver-resampler MiniCPM-V releases as openbmb publishes them (HF <c>minicpmv</c>, remote-code class <c>MiniCPMV</c>: MiniCPM-Llama3-V 2.5,
/// MiniCPM-V 2.6, MiniCPM-V 4.0, MiniCPM-V 4.5) → canonical <c>decoder</c>, the same model llama.cpp's legacy converter gives (GGUF text model plus
/// the <c>resampler</c> mmproj, <c>ClipGgufMapping</c>). The checkpoint holds three parts: <c>vpm.*</c>, the SigLIP tower (Idefics2's for 2.5) whose
/// 70×70 position grid is read by NaViT buckets (2.5 packs every view into one row of patches: <c>bucket_row</c>); <c>resampler.*</c>, the perceiver
/// resampler (learned <c>query</c> rows, <c>kv_proj</c>, LayerNorms, one <c>nn.MultiheadAttention</c> with the fused <c>attn.in_proj_weight</c>, and
/// <c>proj</c>, a matrix applied as x · proj, i.e. the transpose of a linear weight); and <c>llm.*</c>, the text model, whose class the release's
/// config derives from: Llama 3 (2.5), Qwen2 (2.6), Llama with longrope (4.0: openbmb's MiniCPM4 text reparametrized, no <c>scale_emb</c>) and Qwen3
/// (4.5), chosen by the config's <c>version</c>. No release's text config has a <c>scale_emb</c>, so the image rows enter the text model as the
/// resampler writes them (<c>embeddings.text_scaled</c> false); the GGUF form instead sets it, as llama.cpp scales every row by the text model's
/// embedding scale (minicpmv-surgery.py divides <c>resampler.proj</c> by <c>scale_emb</c> when the text config has one). The slicing settings come from <c>preprocessor_config.json</c> (MiniCPMVImageProcessor:
/// <c>scale_resolution</c>, <c>max_slice_nums</c>, <c>slice_mode</c>, <c>norm_mean</c> / <c>norm_std</c>) with <c>slice_config</c> as fallback; the
/// prompt writes <c>&lt;image_id&gt;</c> ids and one <c>&lt;slice&gt;</c> block per slice from 2.6 on, 2.5 none and all slices in one block.
/// MiniCPM-o 2.6 (HF <c>minicpmo</c>, class <c>MiniCPMO</c>, version 2.6) is MiniCPM-V 2.6's vision + Qwen2 text model plus speech parts
/// (<c>apm.*</c> Whisper encoder, <c>audio_projection_layer.*</c>, <c>tts.*</c>): the audio tower and its projector map onto the canonical pooled
/// Whisper tower (<c>MiniCpmVResamplerHfMapping.Audio.cs</c>, #780), the TTS is skipped (it loads from a folder of its own: <see cref="MiniCpmoChatTtsImporter"/>, #995).
/// </summary>
internal sealed partial class MiniCpmVResamplerHfMapping : IHfArchitectureMapping
{
    private const string TowerPrefix = "vpm.";
    private const string ResamplerPrefix = "resampler.";

    /// <summary>MiniCPM-o's speech output (the conditional TTS), which the import leaves out; the audio input is mapped (<see cref="IsAudioTensor"/>).</summary>
    private static readonly string[] s_omniPrefixes = ["tts."];
    private static readonly DecoderHfMapping s_text = new();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)$")]
    private static partial Regex EncoderLayer();

    private static readonly Dictionary<string, string> s_tower = new(StringComparer.Ordinal)
    {
        ["embeddings.patch_embedding.bias"] = "vision.patch_embed.bias",
        ["embeddings.position_embedding.weight"] = "vision.position_embedding.weight",
        ["post_layernorm.weight"] = "vision.post_norm.weight",
        ["post_layernorm.bias"] = "vision.post_norm.bias",
    };

    private static readonly Dictionary<string, string> s_layer = new(StringComparer.Ordinal)
    {
        ["layer_norm1.weight"] = "input_norm.weight",
        ["layer_norm1.bias"] = "input_norm.bias",
        ["layer_norm2.weight"] = "post_attention_norm.weight",
        ["layer_norm2.bias"] = "post_attention_norm.bias",
        ["self_attn.q_proj.weight"] = "attention.q.weight",
        ["self_attn.q_proj.bias"] = "attention.q.bias",
        ["self_attn.k_proj.weight"] = "attention.k.weight",
        ["self_attn.k_proj.bias"] = "attention.k.bias",
        ["self_attn.v_proj.weight"] = "attention.v.weight",
        ["self_attn.v_proj.bias"] = "attention.v.bias",
        ["self_attn.out_proj.weight"] = "attention.o.weight",
        ["self_attn.out_proj.bias"] = "attention.o.bias",
        ["mlp.fc1.weight"] = "mlp.up.weight",
        ["mlp.fc1.bias"] = "mlp.up.bias",
        ["mlp.fc2.weight"] = "mlp.down.weight",
        ["mlp.fc2.bias"] = "mlp.down.bias",
    };

    private static readonly Dictionary<string, string> s_resampler = new(StringComparer.Ordinal)
    {
        ["query"] = "vision.resampler.query",
        ["kv_proj.weight"] = "vision.resampler.kv_proj.weight",
        ["ln_q.weight"] = "vision.resampler.q_norm.weight",
        ["ln_q.bias"] = "vision.resampler.q_norm.bias",
        ["ln_kv.weight"] = "vision.resampler.kv_norm.weight",
        ["ln_kv.bias"] = "vision.resampler.kv_norm.bias",
        ["ln_post.weight"] = "vision.resampler.post_norm.weight",
        ["ln_post.bias"] = "vision.resampler.post_norm.bias",
        ["attn.out_proj.weight"] = "vision.resampler.attention.o.weight",
        ["attn.out_proj.bias"] = "vision.resampler.attention.o.bias",
    };

    /// <inheritdoc/>
    public string Architecture => s_text.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["minicpmv", "minicpmo"];

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (Release(config) is null)
        {
            yield return $"{config.ModelType}: version '{VersionText(config)}' is not supported (2.5, 2.6, 4.0, 4.5; MiniCPM-V 2.0 and 4.6+ use other layouts)";
        }

        if (config.Has("scale_emb"))
        {
            // The remote code would scale only the prompt's token embeddings (the Llama / Qwen text class embeds generated tokens unscaled);
            // no release has such a config.
            yield return "minicpmv: a text config with scale_emb is not supported";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        if (Validate(c).FirstOrDefault() is { } problem)
        {
            throw new NotSupportedException(problem + ".");
        }

        var release = Release(c)!;
        using var text = c.AsModelType(release.TextModelType);
        var md = new Dictionary<string, object>(s_text.MapHyperParameters(text, options), StringComparer.Ordinal);
        AddVisionHyperParameters(c, md, Architecture, text.Int("hidden_size"), release.V25);
        if (HasAudio(c))
        {
            foreach (var (k, v) in AudioHyperParameters(c, Architecture))
            {
                md[k] = v;
            }
        }

        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var release = Release(c) ?? throw new NotSupportedException($"minicpmv: version '{VersionText(c)}' is not supported.");
        int layers = TowerLayers(c);
        var textTensors = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var vision = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        var unmapped = new List<string>();
        bool audio = HasAudio(c);
        foreach (var (name, tensor) in tensors)
        {
            if (IsAudioTensor(name) && c.ModelType == "minicpmo")
            {
                continue;   // mapped below (or, with init_audio false, unused)
            }

            if (name.StartsWith("llm.", StringComparison.Ordinal))
            {
                textTensors[name["llm.".Length..]] = tensor;
                continue;
            }

            if (s_omniPrefixes.Any(p => name.StartsWith(p, StringComparison.Ordinal)))
            {
                // MiniCPM-o: speech output is not imported.
                continue;
            }

            var mapped = MapVisionTensor(name, tensor, layers, out bool unused);
            if (mapped.Count > 0)
            {
                foreach (var w in mapped)
                {
                    vision[w.Name] = w;
                }
            }
            else if (!unused)
            {
                unmapped.Add(name);
            }
        }

        if (unmapped.Count > 0)
        {
            throw new NotSupportedException($"minicpmv: unmapped tensors: {string.Join(", ", unmapped.Take(8))}{(unmapped.Count > 8 ? ", ..." : "")}.");
        }

        using var text = c.AsModelType(release.TextModelType);
        var weights = new Dictionary<string, WeightInfo>(s_text.MapWeights(text, textTensors, options), StringComparer.Ordinal);
        if (!weights.ContainsKey("lm_head.weight") && textTensors.TryGetValue("lm_head.weight", out var head))
        {
            // The releases store an untied head; a stored head is always the one the model uses.
            weights["lm_head.weight"] = WeightTransforms.Plain(head.ToWeightInfo(), "lm_head.weight");
        }

        foreach (var (name, w) in vision)
        {
            weights[name] = w;
        }

        if (audio)
        {
            foreach (var (name, w) in MapAudioWeights(tensors))
            {
                weights[name] = w;
            }
        }

        return weights;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> MapAttachments(HfConfig config, string directory)
        => HasAudio(config) ? AudioAttachments(config) : new Dictionary<string, IWeightSource>();

    /// <inheritdoc/>
    /// <remarks>
    /// MiniCPM-o 2.6's own voice (#1162): a <c>tts/</c> folder inside the checkpoint folder that <see cref="MiniCpmoChatTtsImporter"/> opens (the TTS cut out of
    /// the checkpoint, <c>fetch_minicpmo26_tts.py</c>) is the <see cref="Vision.AuxiliaryRoles.SpeechGenerator"/>; it decodes to audio itself (no decoder).
    /// </remarks>
    public IReadOnlyDictionary<string, string> FindPairedModels(string directory)
    {
        var paired = new Dictionary<string, string>(StringComparer.Ordinal);
        string tts = Path.Combine(directory, "tts");
        if (Directory.Exists(tts) && new MiniCpmoChatTtsImporter().CanOpen(tts))
        {
            paired[Vision.AuxiliaryRoles.SpeechGenerator] = tts;
        }

        return paired;
    }

    /// <summary>A release: the text model's model type and whether it is MiniCPM-Llama3-V 2.5 (no image ids, all slices in one block, row buckets).</summary>
    private sealed record ReleaseInfo(string TextModelType, bool V25);

    private static string VersionText(HfConfig c)
        => c.Root.TryGetProperty("version", out var v) ? v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : v.GetRawText() : "(none)";

    private static ReleaseInfo? Release(HfConfig c)
    {
        // config.json writes the version as a number (2.6, 4.0, 4.5) or a string ("2.5"); the remote code's default is 2.0.
        string text = VersionText(c);
        if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double version))
        {
            return null;
        }

        return version switch
        {
            2.5 => new ReleaseInfo("llama", true),
            2.6 => new ReleaseInfo("qwen2", false),
            4.0 => new ReleaseInfo("llama", false),
            4.5 => new ReleaseInfo("qwen3", false),
            _ => null,
        };
    }

    private static JsonElement VisionConfig(HfConfig c)
        => c.Root.TryGetProperty("vision_config", out var vc) && vc.ValueKind == JsonValueKind.Object ? vc
            : throw new InvalidDataException("minicpmv: config.json has no vision_config.");

    /// <summary>The tower's layers the model runs: all of them, or all but the last with <c>drop_vision_last_layer</c>.</summary>
    private static int TowerLayers(HfConfig c)
    {
        var vc = VisionConfig(c);
        int layers = vc.TryGetProperty("num_hidden_layers", out var n) ? n.GetInt32() : throw new InvalidDataException("minicpmv: vision_config.num_hidden_layers is missing.");
        bool drop = c.Root.TryGetProperty("drop_vision_last_layer", out var d) && d.ValueKind == JsonValueKind.True;
        return drop ? layers - 1 : layers;
    }

    private static void AddVisionHyperParameters(HfConfig c, Dictionary<string, object> md, string architecture, int textHiddenSize, bool v25)
    {
        var vc = VisionConfig(c);
        string a = architecture + ".vision.";
        int Int(string k) => vc.TryGetProperty(k, out var v) ? v.GetInt32() : throw new InvalidDataException($"minicpmv: config.json vision_config.{k} is missing.");
        int IntOr(string k, int d) => vc.TryGetProperty(k, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : d;
        int patch = Int("patch_size");
        md[a + "layer_count"] = TowerLayers(c);
        md[a + "hidden_size"] = Int("hidden_size");
        md[a + "ffn_hidden_size"] = Int("intermediate_size");
        md[a + "head_count"] = Int("num_attention_heads");
        md[a + "norm_eps"] = vc.TryGetProperty("layer_norm_eps", out var eps) ? (float)eps.GetDouble() : 1e-6f;
        string act = vc.TryGetProperty("hidden_act", out var ha) ? ha.GetString() ?? "gelu_pytorch_tanh" : "gelu_pytorch_tanh";
        md[a + "activation"] = act switch
        {
            "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => "gelu_tanh",
            "gelu" => "gelu",
            _ => throw new NotSupportedException($"minicpmv: vision_config.hidden_act '{act}' is not supported."),
        };
        md[a + "norm.type"] = "layer";
        md[a + "patch_size"] = patch;
        md[a + "temporal_patch_size"] = 1;
        md[a + "in_channels"] = IntOr("num_channels", 3);
        md[a + "spatial_merge_size"] = 1;
        int side = IntOr("image_size", 980) / patch;
        md[a + "position_embedding_count"] = side * side;
        md[a + "rope.base"] = 0f;
        md[a + "out_hidden_size"] = textHiddenSize;
        md[a + "min_pixels"] = 0L;
        md[a + "max_pixels"] = 0L;
        md[a + "merger.activation"] = "gelu";
        md[a + "resampler.queries"] = c.GetInt("query_num") ?? 64;

        // MiniCPMVImageProcessor's settings, then the model config's slice_config, then the processor's defaults.
        using var pre = ReadPreprocessorConfig(c.Directory);
        JsonElement? slice = c.Root.TryGetProperty("slice_config", out var sc) && sc.ValueKind == JsonValueKind.Object ? sc : null;
        JsonElement? Setting(string k) => pre is not null && pre.RootElement.TryGetProperty(k, out var v) && v.ValueKind != JsonValueKind.Null ? v
            : slice is { } s && s.TryGetProperty(k, out var sv) && sv.ValueKind != JsonValueKind.Null ? sv
            : c.Root.TryGetProperty(k, out var rv) && rv.ValueKind != JsonValueKind.Null ? rv : null;
        int SettingInt(string k, int d) => Setting(k) is { ValueKind: JsonValueKind.Number } v ? v.GetInt32() : d;
        bool SettingBool(string k, bool d) => Setting(k) is { } v && v.ValueKind is JsonValueKind.True or JsonValueKind.False ? v.GetBoolean() : d;
        float[]? SettingFloats(string k) => Setting(k) is { ValueKind: JsonValueKind.Array } v ? v.EnumerateArray().Select(x => (float)x.GetDouble()).ToArray() : null;

        md[a + "tile_size"] = SettingInt("scale_resolution", 448);
        md[a + "tile.max_tiles"] = SettingBool("slice_mode", true) ? SettingInt("max_slice_nums", 9) : 1;
        md[a + "image_mean"] = SettingFloats("norm_mean") ?? SettingFloats("image_mean") ?? [0.5f, 0.5f, 0.5f];
        md[a + "image_std"] = SettingFloats("norm_std") ?? SettingFloats("image_std") ?? [0.5f, 0.5f, 0.5f];
        if (!v25 && !SettingBool("use_image_id", true))
        {
            throw new NotSupportedException($"minicpmv: use_image_id = false is not supported for version {VersionText(c)}.");
        }

        md[a + "tile.image_id"] = !v25;
        md[a + "tile.slice_frame"] = v25 ? "image" : "slice";
        md[a + "position_embedding.interpolation"] = v25 ? "bucket_row" : "bucket";
        md[a + "tile.layout"] = "minicpmv";
        md[a + "tile.min_tiles"] = 1;
        md[a + "resize.pass_order"] = "pillow";
        md[a + "image_token"] = "<unk>";
        md[a + "image_begin_token"] = "<image>";
        md[a + "image_end_token"] = "</image>";
    }

    /// <summary>Maps one tower or resampler tensor (the fused attention projection to three); empty when it has no canonical counterpart.</summary>
    private static List<WeightInfo> MapVisionTensor(string rawName, SafetensorsTensor t, int layers, out bool unused)
    {
        unused = false;
        var w = t.ToWeightInfo();
        if (rawName.StartsWith(TowerPrefix, StringComparison.Ordinal))
        {
            string name = rawName[TowerPrefix.Length..];
            if (name == "embeddings.patch_embedding.weight")
            {
                // [hidden, C, p, p] is already the canonical (channel, row, column) order, flattened to [hidden, C·p·p].
                long hidden = w.Shape[0].Fixed;
                return [w.As("vision.patch_embed.weight", new Shape(hidden, w.Shape.Elements() / hidden))];
            }

            if (s_tower.TryGetValue(name, out var towerName))
            {
                return [WeightTransforms.Plain(w, towerName)];
            }

            var m = EncoderLayer().Match(name);
            if (m.Success && s_layer.TryGetValue(m.Groups[2].Value, out var layerName))
            {
                int layer = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
                if (layer >= layers)
                {
                    unused = true;   // drop_vision_last_layer: the remote code never runs it
                    return [];
                }

                return [WeightTransforms.Plain(w, $"vision.layers.{layer}.{layerName}")];
            }

            return [];
        }

        if (!rawName.StartsWith(ResamplerPrefix, StringComparison.Ordinal))
        {
            return [];
        }

        string r = rawName[ResamplerPrefix.Length..];
        if (s_resampler.TryGetValue(r, out var resamplerName))
        {
            return [WeightTransforms.Plain(w, resamplerName)];
        }

        switch (r)
        {
            case "attn.in_proj_weight":
            case "attn.in_proj_bias":
            {
                // nn.MultiheadAttention's fused [3E, ...] projection: q, k, v rows in that order.
                string suffix = r.EndsWith("weight", StringComparison.Ordinal) ? "weight" : "bias";
                long e = w.Shape[0].Fixed / 3;
                return
                [
                    w.RowSlice($"vision.resampler.attention.q.{suffix}", 0, e),
                    w.RowSlice($"vision.resampler.attention.k.{suffix}", e, e),
                    w.RowSlice($"vision.resampler.attention.v.{suffix}", 2 * e, e),
                ];
            }
            case "proj":
            {
                // x · proj: the linear weight is its transpose.
                long rows = w.Shape[0].Fixed;
                long cols = w.Shape[1].Fixed;
                return [w.As("resampler.proj", new Shape(1, rows * cols)).TransposeRowBlocks("vision.resampler.proj.weight", rows, cols)
                    .As("vision.resampler.proj.weight", new Shape(cols, rows))];
            }
            case "pos_embed":
                // Older releases keep the 2-D sincos table as a buffer; the graph computes each view's embedding itself.
                unused = true;
                return [];
            default:
                return [];
        }
    }

    private static JsonDocument? ReadPreprocessorConfig(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllBytes(path), new JsonDocumentOptions { AllowTrailingCommas = true }) : null;
    }
}
