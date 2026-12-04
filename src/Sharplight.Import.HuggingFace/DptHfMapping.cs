using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face DPT (<c>dpt</c>: DPTForDepthEstimation) → canonical <c>dpt_depth</c> (documented on <c>DepthEstimationAdapter</c>). Three forms:
/// <list type="bullet">
/// <item>DPT on its own ViT (<c>Intel/dpt-large</c>): the ViT is mapped by <see cref="VitHfMapping"/> from the checkpoint's own configuration and stored
/// under <c>backbone.</c>; the taps are the encoder's layer outputs without the final norm (<c>tap_norm</c> false), the class token enters each tap
/// through DPT's <c>project</c> readout.</item>
/// <item>DPT-hybrid (<c>is_hybrid</c>, <c>Intel/dpt-hybrid-midas</c>): a BiT ResNet (<c>stem</c> "bit", weights under <c>stem.</c>, convolution weights
/// standardized here) whose first two stages are the first two neck inputs (<c>neck_ignore_stages</c> 0, 1: no reassemble) and whose last stage enters
/// the ViT through the 1x1 projection (<c>backbone.patch_embed</c>); the last two neck inputs are ViT taps.</item>
/// <item>DPT on a DINOv2 <c>backbone_config</c> (<c>facebook/dpt-dinov2-*-nyu</c> / <c>-kitti</c>): the DINOv2 under <c>backbone.</c>, taps with the
/// final norm when <c>apply_layernorm</c> is set, bias-free fusion convolutions and the head projection (<c>add_projection</c>, <c>head.proj</c>).</item>
/// <item>DPT on a Swin-v2 <c>backbone_config</c> (MiDaS 3.1 <c>Intel/dpt-swinv2-tiny-256</c> / <c>-base-384</c> / <c>-large-384</c>): the Swinv2Backbone under
/// <c>backbone.</c> (<c>backbone.type</c> "swinv2"), whose four stage maps go straight into <c>neck.convs</c> (transformers' DPTNeck has no reassemble stage for
/// it). The graph runs on the processor's square, which must equal the backbone's <c>image_size</c> (windows are clamped by the configured grid).</item>
/// </list>
/// Batch norm in the fusion units is folded into their convolutions. The graph runs on the square input of the stored processor (384 px, or the
/// backbone's 518 px for processors that do not resize: the DINOv2 heads pad the unresized image to a multiple of 14 in transformers).
/// Not supported: the <c>add</c> readout and the semantic-segmentation head.
/// </summary>
internal sealed partial class DptHfMapping : IHfArchitectureMapping
{
    private readonly VitHfMapping _backbone = new();

    /// <inheritdoc/>
    public string Architecture => "dpt_depth";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["dpt"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.GetBool("is_hybrid") == true)
        {
            foreach (var problem in ValidateBit(c))
            {
                yield return problem;
            }
        }
        else if (c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } backbone)
        {
            string type = backbone.TryGetProperty("model_type", out var t) ? t.GetString() ?? "" : "";
            bool Flag(string key) => backbone.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.True;
            if (type is not ("dinov2" or "beit" or "swinv2"))
            {
                yield return $"dpt: DPT on a '{type}' backbone is not supported; only DPT's own ViT, the hybrid BiT stem, BEiT, DINOv2 and Swin-v2.";
            }
            else if (type == "swinv2")
            {
                foreach (var problem in ValidateSwinv2(c, backbone))
                {
                    yield return problem;
                }
            }
            else if (type == "beit" && (!Flag("use_relative_position_bias") || Flag("use_shared_relative_position_bias") || Flag("add_fpn")
                || Flag("reshape_hidden_states") || Flag("use_absolute_position_embeddings")))
            {
                yield return "dpt: only BEiT backbones with a relative position bias per layer, no absolute positions, no FPN and token feature maps are supported.";
            }
            else if (backbone.TryGetProperty("use_swiglu_ffn", out var swiglu) && swiglu.ValueKind == JsonValueKind.True)
            {
                yield return "dpt: the DINOv2 SwiGLU feed-forward (giant models) is not supported.";
            }
            else if (backbone.TryGetProperty("reshape_hidden_states", out var reshape) && reshape.ValueKind == JsonValueKind.True)
            {
                yield return "dpt: a DINOv2 backbone with reshape_hidden_states is not supported.";
            }
        }
        else if (c.GetString("backbone") is not null)
        {
            yield return "dpt: DPT on a named (timm) backbone is not supported.";
        }

        if (c.Get("neck_ignore_stages") is { ValueKind: JsonValueKind.Array } ignored
            && !ignored.EnumerateArray().Select(v => v.GetInt32()).SequenceEqual(c.GetBool("is_hybrid") == true ? [0, 1] : []))
        {
            yield return "dpt: neck_ignore_stages other than the hybrid models' 0, 1 are not supported.";
        }

        if ((c.GetString("readout_type") ?? "project") is not ("project" or "ignore"))
        {
            yield return $"dpt: readout '{c.GetString("readout_type")}' is not supported.";
        }

        if (c.GetBool("add_projection") == true && c.Int("fusion_hidden_size") != 256)
        {
            yield return "dpt: the head projection needs fusion_hidden_size 256.";
        }

        if (c.Architectures.Count > 0 && !c.Architectures.Any(a => a.Contains("DepthEstimation", StringComparison.Ordinal)))
        {
            yield return "dpt: only the depth-estimation head is supported.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        if (BackboneType(c) == "swinv2")
        {
            return MapSwinv2HyperParameters(c);
        }

        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        using var backbone = BackboneConfig(c);
        foreach (var (key, value) in _backbone.MapHyperParameters(backbone, options))
        {
            md[key.StartsWith("vit.", StringComparison.Ordinal) ? a + "backbone." + key["vit.".Length..] : key] = value;
        }

        md.Remove(CanonicalKeys.ClassifierLabels);
        md.Remove(CanonicalKeys.ClassifierActivation);
        md[CanonicalKeys.ImageProcessor] = FixedSquare((string)md[CanonicalKeys.ImageProcessor], (int)md[a + "backbone.image_size"]);
        bool hybrid = c.GetBool("is_hybrid") == true;
        if (c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } nested && !hybrid)
        {
            // Dinov2Backbone: out_indices count hidden_states with the embeddings at 0, so index i is layer i's output (1-based tap i).
            md[a + "tap_layers"] = string.Join(',', nested.GetProperty("out_indices").EnumerateArray().Select(v => v.GetInt32()));
            // Dinov2Backbone applies its final norm to the feature maps when apply_layernorm is set; BeitBackbone never does.
            md[a + "tap_norm"] = BackboneType(c) == "dinov2" && (!nested.TryGetProperty("apply_layernorm", out var norm) || norm.ValueKind != JsonValueKind.False);
        }
        else
        {
            // backbone_out_indices index the layer outputs (hidden_states[1:]), so layer i's output is the 1-based tap i + 1; the hybrid models'
            // first two entries stand for the BiT stages that replace those taps.
            var outputs = c.Get("backbone_out_indices")!.Value.EnumerateArray().Select(v => v.GetInt32() + 1).Skip(hybrid ? 2 : 0);
            md[a + "tap_layers"] = string.Join(',', outputs);
            md[a + "tap_norm"] = false;
        }

        if (hybrid)
        {
            var bit = c.Get("backbone_config")!.Value;
            md[a + "stem"] = "bit";
            md[a + "stem.taps"] = 2;
            md[a + "stem.depths"] = string.Join(',', bit.GetProperty("depths").EnumerateArray().Select(v => v.GetInt32()));
            md[a + "stem.hidden_sizes"] = string.Join(',', bit.GetProperty("hidden_sizes").EnumerateArray().Take(bit.GetProperty("depths").GetArrayLength()).Select(v => v.GetInt32()));
            md[a + "stem.groups"] = bit.TryGetProperty("num_groups", out var groups) ? groups.GetInt32() : 32;
        }

        md[a + "neck.readout"] = c.GetString("readout_type") ?? "project";
        md[a + "neck.fusion_doubling"] = true;
        md[a + "neck.hidden_sizes"] = string.Join(',', c.Get("neck_hidden_sizes")!.Value.EnumerateArray().Select(v => v.GetInt32()));
        md[a + "neck.factors"] = string.Join(',', c.Get("reassemble_factors")!.Value.EnumerateArray().Select(v => v.GetDouble().ToString("R", CultureInfo.InvariantCulture)));
        md[a + "fusion_hidden_size"] = c.Int("fusion_hidden_size");
        md[a + "head.hidden_size"] = c.GetInt("head_hidden_size") ?? c.Int("fusion_hidden_size") / 2;
        return md;
    }

    private static IEnumerable<string> ValidateSwinv2(HfConfig c, JsonElement swin)
    {
        int[] Ints(string key) => swin.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray().Select(e => e.GetInt32())] : [];
        int Int(string key, int fallback) => swin.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;
        int[] depths = Ints("depths");
        int embed = Int("embed_dim", 96);
        int[] necks = c.Get("neck_hidden_sizes") is { ValueKind: JsonValueKind.Array } n ? [.. n.EnumerateArray().Select(e => e.GetInt32())] : [];
        if (swin.TryGetProperty("use_absolute_embeddings", out var absolute) && absolute.ValueKind == JsonValueKind.True)
        {
            yield return "dpt: Swin-v2 backbones with absolute position embeddings are not supported.";
        }

        if (Int("patch_size", 4) != 4 || (swin.TryGetProperty("hidden_act", out var act) && act.GetString() != "gelu")
            || (swin.TryGetProperty("qkv_bias", out var qkv) && qkv.ValueKind == JsonValueKind.False))
        {
            yield return "dpt: only Swin-v2 backbones with 4 x 4 patches, GELU and query / value biases are supported.";
        }

        if (depths.Length != necks.Length || !Ints("out_indices").SequenceEqual(Enumerable.Range(1, depths.Length))
            || necks.Select((v, i) => v != embed << i).Any(bad => bad))
        {
            yield return "dpt: the Swin-v2 backbone must output every stage (out_indices 1..n) into neck_hidden_sizes of embed_dim · 2^i.";
        }

        int configured = Int("image_size", 224);
        int size = HfImageProcessorConfig.InputSize(HfImageProcessorConfig.Read(c.Directory, configured), configured);
        if (size != configured || size % 32 != 0 || size / 4 >> (depths.Length - 1) < 1)
        {
            // Swinv2Layer clamps windows by the configured grid; the graph runs on the processor's square.
            yield return $"dpt: the Swin-v2 processor size {size} must equal the backbone's image_size {configured} and be a multiple of 32.";
        }
    }

    // DPT on Swin-v2: the backbone's own settings, the neck without reassemble stage (backbone.type "swinv2" in DepthEstimationAdapter).
    private IReadOnlyDictionary<string, object> MapSwinv2HyperParameters(HfConfig c)
    {
        string a = Architecture + ".";
        var swin = c.Get("backbone_config")!.Value;
        string List(string key) => string.Join(',', swin.GetProperty(key).EnumerateArray().Select(v => v.GetInt32()));
        int configured = swin.TryGetProperty("image_size", out var s) ? s.GetInt32() : 224;
        var processor = HfImageProcessorConfig.Read(c.Directory, configured);
        int depthCount = swin.GetProperty("depths").GetArrayLength();
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.ImageProcessor] = processor.ToJson().ToJsonString(),
            [a + "backbone.type"] = "swinv2",
            [a + "backbone.image_size"] = HfImageProcessorConfig.InputSize(processor, configured),
            [a + "backbone.patch_size"] = 4,
            [a + "backbone.embed_dim"] = swin.TryGetProperty("embed_dim", out var e) ? e.GetInt32() : 96,
            [a + "backbone.depths"] = List("depths"),
            [a + "backbone.head_counts"] = List("num_heads"),
            [a + "backbone.window"] = swin.TryGetProperty("window_size", out var w) ? w.GetInt32() : 7,
            [a + "backbone.pretrained_windows"] = swin.TryGetProperty("pretrained_window_sizes", out var pw) && pw.ValueKind == JsonValueKind.Array
                ? string.Join(',', pw.EnumerateArray().Select(v => v.GetInt32())) : string.Join(',', Enumerable.Repeat(0, depthCount)),
            [a + "backbone.norm_eps"] = swin.TryGetProperty("layer_norm_eps", out var eps) ? (float)eps.GetDouble() : 1e-5f,
            [a + "neck.fusion_doubling"] = true,
            [a + "neck.hidden_sizes"] = string.Join(',', c.Get("neck_hidden_sizes")!.Value.EnumerateArray().Select(v => v.GetInt32())),
            [a + "fusion_hidden_size"] = c.Int("fusion_hidden_size"),
            [a + "head.hidden_size"] = c.GetInt("head_hidden_size") ?? c.Int("fusion_hidden_size") / 2,
        };
    }

    // Swinv2Backbone weights (prefix stripped) → Swinv2Backbone's canonical names under backbone.
    private static string? RenameSwinv2(string name)
    {
        switch (name)
        {
            case "embeddings.patch_embeddings.projection.weight": return "backbone.patch_embed.weight";
            case "embeddings.patch_embeddings.projection.bias": return "backbone.patch_embed.bias";
            case "embeddings.norm.weight" or "embeddings.norm.bias": return "backbone.patch_norm." + name["embeddings.norm.".Length..];
        }

        if (Swinv2MergeName().Match(name) is { Success: true } merge)
        {
            return $"backbone.layers.{merge.Groups[1].Value}.merge.{merge.Groups[2].Value}";
        }

        if (Swinv2BlockName().Match(name) is not { Success: true } m)
        {
            return null;
        }

        string? module = m.Groups[3].Value switch
        {
            "attention.self.query" => "attn.q",
            "attention.self.key" => "attn.k",
            "attention.self.value" => "attn.v",
            "attention.output.dense" => "attn.o",
            "attention.self.continuous_position_bias_mlp.0" => "attn.cpb.fc1",
            "attention.self.continuous_position_bias_mlp.2" => "attn.cpb.fc2",
            "layernorm_before" => "norm1",
            "layernorm_after" => "norm2",
            "intermediate.dense" => "mlp.up",
            "output.dense" => "mlp.down",
            _ => null,
        };
        string prefix = $"backbone.layers.{m.Groups[1].Value}.blocks.{m.Groups[2].Value}.";
        return m.Groups[4].Value == "logit_scale" ? (m.Groups[3].Value == "attention.self" ? prefix + "attn.logit_scale" : null)
            : module is null ? null : $"{prefix}{module}.{m.Groups[4].Value}";
    }

    // The graph has a fixed square input: processors that do not resize (the DINOv2 heads pad the unresized image) resize to the backbone's size instead.
    private static string FixedSquare(string processorJson, int size)
    {
        using var document = JsonDocument.Parse(processorJson);
        var processor = Imaging.ImageProcessorConfig.FromJson(document.RootElement);
        return processor.ResizeMode == Imaging.ImageResizeMode.None
            ? (processor with { ResizeMode = Imaging.ImageResizeMode.Exact, Width = size, Height = size }).ToJson().ToJsonString()
            : processorJson;
    }

    private static IEnumerable<string> ValidateBit(HfConfig c)
    {
        if (c.Get("backbone_config") is not { ValueKind: JsonValueKind.Object } bit)
        {
            yield return "dpt: the hybrid model has no BiT backbone_config.";
            yield break;
        }

        string Text(string key) => bit.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
        double Number(string key, double fallback) => bit.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetDouble() : fallback;
        if (Text("model_type") != "bit" || Text("layer_type") != "bottleneck" || !Text("global_padding").Equals("SAME", StringComparison.OrdinalIgnoreCase)
            || (bit.TryGetProperty("embedding_dynamic_padding", out var dynamic) && dynamic.ValueKind != JsonValueKind.True)
            || Number("width_factor", 1) != 1 || (Text("hidden_act") is not ("relu" or "")) || Number("embedding_size", 64) != 64
            || !bit.TryGetProperty("depths", out var depths) || depths.GetArrayLength() != 3
            || Number("output_stride", 32) < 32)
        {
            yield return "dpt: only the hybrid models' BiT form is supported (bottleneck blocks, SAME padding, three stages, width factor 1, ReLU).";
        }

        if ((c.GetString("readout_type") ?? "project") != "project")
        {
            yield return "dpt: the hybrid models need the project readout.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        bool swinv2 = BackboneType(c) == "swinv2";
        using var backbone = swinv2 ? null : BackboneConfig(c);
        string prefix = c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } && c.GetBool("is_hybrid") != true ? "backbone." : "dpt.";
        const string BitPrefix = "embeddings.backbone.bit.";
        var collector = new HfWeightCollector();
        var inner = tensors.Where(t => t.Key.StartsWith(prefix, StringComparison.Ordinal) && !t.Key.StartsWith(prefix + BitPrefix, StringComparison.Ordinal) && !IsBeitOnly(t.Key, t.Value, collector))
            .ToDictionary(t => t.Key[prefix.Length..] switch
            {
                // The hybrid models' 1x1 projection of the BiT features is the ViT's patch embedding.
                "embeddings.projection.weight" => "embeddings.patch_embeddings.projection.weight",
                "embeddings.projection.bias" => "embeddings.patch_embeddings.projection.bias",
                var name => name,
            }, t => t.Value, StringComparer.Ordinal);
        if (swinv2)
        {
            foreach (var (name, tensor) in inner)
            {
                if (RenameSwinv2(name) is { } canonical)
                {
                    collector.Add(WeightValues.ToF32(tensor.ToWeightInfo(), canonical));
                }
                else
                {
                    collector.AddUnmapped(prefix + name);
                }
            }
        }
        else
        {
            foreach (var (name, weight) in _backbone.MapWeights(backbone!, inner, options))
            {
                collector.Add(weight.As("backbone." + name));
            }
        }

        MapBit(tensors, prefix + BitPrefix, collector);
        bool batchNorm = c.GetBool("use_batch_norm_in_fusion_residual") == true;
        foreach (var (rawName, tensor) in tensors)
        {
            if (rawName.StartsWith(prefix, StringComparison.Ordinal) || rawName.StartsWith("auxiliary_head.", StringComparison.Ordinal))
            {
                continue;
            }

            if (batchNorm && FusionNormName().Match(rawName) is { Success: true } norm)
            {
                // Folded into the convolution it follows (below).
                continue;
            }

            if (batchNorm && FusionName().Match(rawName) is { Success: true, Groups: var g } && g[3].Success && g[5].Value == "weight")
            {
                string unit = $"neck.fusion_stage.layers.{g[1].Value}.residual_layer{g[3].Value}.";
                SafetensorsTensor N(string suffix) => tensors[$"{unit}batch_norm{g[4].Value}.{suffix}"];
                string conv = $"neck.fusion.{g[1].Value}.res{g[3].Value}.conv{g[4].Value}";
                var (w, bias) = HfBatchNormFolding.Fold(tensor.ToWeightInfo(), N("weight").ToWeightInfo(), N("bias").ToWeightInfo(), N("running_mean").ToWeightInfo(),
                    N("running_var").ToWeightInfo(), 1e-5f, conv, tensors.TryGetValue(unit + $"convolution{g[4].Value}.bias", out var own) ? own.ToWeightInfo() : null);
                collector.Add(w);
                collector.Add(bias);
                continue;
            }

            if (batchNorm && FusionName().Match(rawName) is { Success: true, Groups: var gb } && gb[3].Success && gb[5].Value == "bias")
            {
                continue;
            }

            string? canonical = Rename(rawName);
            if (canonical is null)
            {
                collector.AddUnmapped(rawName);
                continue;
            }

            collector.Add(tensor.ToWeightInfo().As(canonical));
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    private static string? Rename(string name)
    {
        if (ReassembleName().Match(name) is { Success: true } reassemble)
        {
            return $"neck.reassemble.{reassemble.Groups[1].Value}.{(reassemble.Groups[2].Value == "projection" ? "proj" : "resize")}.{reassemble.Groups[3].Value}";
        }

        if (ReadoutName().Match(name) is { Success: true } readout)
        {
            return $"neck.readout.{readout.Groups[1].Value}.{readout.Groups[2].Value}";
        }

        if (ConvName().Match(name) is { Success: true } conv)
        {
            return $"neck.convs.{conv.Groups[1].Value}.weight";
        }

        if (FusionName().Match(name) is { Success: true } fusion)
        {
            string module = fusion.Groups[2].Value == "projection" ? "proj" : $"res{fusion.Groups[3].Value}.conv{fusion.Groups[4].Value}";
            return $"neck.fusion.{fusion.Groups[1].Value}.{module}.{fusion.Groups[5].Value}";
        }

        if (name is "head.projection.weight" or "head.projection.bias")
        {
            return "head.proj." + name[("head.projection.".Length)..];
        }

        // DPTDepthEstimationHead: conv (0), upsample (1), conv (2), ReLU (3), conv (4), ReLU (5).
        if (HeadName().Match(name) is { Success: true } head)
        {
            string? conv2 = head.Groups[1].Value switch { "0" => "conv1", "2" => "conv2", "4" => "conv3", _ => null };
            return conv2 is null ? null : $"head.{conv2}.{head.Groups[2].Value}";
        }

        return null;
    }

    // BEiT's tensors beyond a plain ViT (LayerScale λ1 / λ2, the relative position bias table per layer) go into the collector directly.
    private static bool IsBeitOnly(string rawName, SafetensorsTensor tensor, HfWeightCollector collector)
    {
        if (BeitLayerName().Match(rawName) is not { Success: true } m)
        {
            return false;
        }

        string canonical = m.Groups[2].Value switch
        {
            "lambda_1" => "layer_scale_1.weight",
            "lambda_2" => "layer_scale_2.weight",
            _ => "attention.relative_bias_table",
        };
        collector.Add(WeightValues.ToF32(tensor.ToWeightInfo(), $"backbone.layers.{m.Groups[1].Value}.{canonical}"));
        return true;
    }

    private static string BackboneType(HfConfig c)
        => c.GetBool("is_hybrid") != true && c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } nested && nested.TryGetProperty("model_type", out var type)
            ? type.GetString() ?? "" : "";

    // BiT weights (embedder + encoder stages) → stem.*; convolution weights standardized per output channel (WeightStandardizedConv2d, ε 1e-8).
    private static void MapBit(IReadOnlyDictionary<string, SafetensorsTensor> tensors, string prefix, HfWeightCollector collector)
    {
        foreach (var (rawName, tensor) in tensors)
        {
            if (!rawName.StartsWith(prefix, StringComparison.Ordinal))
            {
                continue;
            }

            string name = rawName[prefix.Length..];
            string? canonical = name.StartsWith("embedder.", StringComparison.Ordinal)
                ? name switch
                {
                    "embedder.convolution.weight" => "stem.embed.conv.weight",
                    "embedder.norm.weight" or "embedder.norm.bias" => "stem.embed." + name["embedder.".Length..],
                    _ => null,
                }
                : BitLayerName().Match(name) is { Success: true } m
                    ? $"stem.stages.{m.Groups[1].Value}.{m.Groups[2].Value}.{(m.Groups[3].Value.StartsWith("downsample.", StringComparison.Ordinal) ? "down." + m.Groups[3].Value["downsample.".Length..] : m.Groups[3].Value)}"
                    : null;
            if (canonical is null)
            {
                collector.AddUnmapped(rawName);
                continue;
            }

            var info = tensor.ToWeightInfo();
            collector.Add(info.Shape.Rank == 4 ? Standardized(info, canonical) : WeightValues.ToF32(info, canonical));
        }
    }

    private static WeightInfo Standardized(WeightInfo conv, string name) => WeightInfo.Derived(name, DataType.F32, conv.Shape, () =>
    {
        var w = WeightValues.ReadFloats(conv);
        long outputs = conv.Shape[0].Fixed;
        long per = w.Length / outputs;
        for (long o = 0; o < outputs; o++)
        {
            var row = w.AsSpan((int)(o * per), (int)per);
            double mean = 0;
            foreach (float v in row)
            {
                mean += v;
            }

            mean /= per;
            double variance = 0;
            foreach (float v in row)
            {
                variance += (v - mean) * (v - mean);
            }

            double scale = 1 / Math.Sqrt(variance / per + 1e-8);
            for (int i = 0; i < row.Length; i++)
            {
                row[i] = (float)((row[i] - mean) * scale);
            }
        }

        return WeightValues.ToBytes(w);
    });

    // The ViT settings as a plain ViT configuration: the checkpoint's own (DPT-Large, hybrid) or its DINOv2 backbone_config (Dinov2Config defaults for
    // the keys the nested one leaves out).
    private static HfConfig BackboneConfig(HfConfig c)
    {
        JsonObject node;
        if (c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } nested && c.GetBool("is_hybrid") != true)
        {
            node = JsonNode.Parse(nested.GetRawText())!.AsObject();
            // BEiT's attention, MLP and norms have ViT's names; VitHfMapping reads them as a plain ViT.
            node["model_type"] = BackboneType(c) == "beit" ? "vit" : "dinov2";
            foreach (var (key, value) in new (string, JsonNode)[] { ("num_hidden_layers", 12), ("layer_norm_eps", 1e-6), ("hidden_act", "gelu"), ("mlp_ratio", 4), ("patch_size", 14), ("image_size", 518) })
            {
                node.TryAdd(key, value);
            }
        }
        else
        {
            node = JsonNode.Parse(c.Root.GetRawText())!.AsObject();
            node["model_type"] = "vit";
        }

        node.Remove("id2label");
        node.Remove("label2id");
        return HfConfig.Parse(node.ToJsonString(), c.Directory);
    }

    [GeneratedRegex(@"^backbone\.encoder\.layer\.(\d+)\.(lambda_1|lambda_2|attention\.attention\.relative_position_bias\.relative_position_bias_table)$")]
    private static partial Regex BeitLayerName();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.downsample\.(reduction\.weight|norm\.weight|norm\.bias)$")]
    private static partial Regex Swinv2MergeName();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.blocks\.(\d+)\.(.+)\.(weight|bias|logit_scale)$")]
    private static partial Regex Swinv2BlockName();

    [GeneratedRegex(@"^encoder\.stages\.(\d+)\.layers\.(\d+)\.((?:downsample\.)?(?:conv\d?|norm\d?)\.(?:weight|bias))$")]
    private static partial Regex BitLayerName();

    [GeneratedRegex(@"^neck\.fusion_stage\.layers\.(\d+)\.residual_layer[12]\.batch_norm[12]\.(weight|bias|running_mean|running_var|num_batches_tracked)$")]
    private static partial Regex FusionNormName();

    [GeneratedRegex(@"^neck\.reassemble_stage\.layers\.(\d+)\.(projection|resize)\.(weight|bias)$")]
    private static partial Regex ReassembleName();

    [GeneratedRegex(@"^neck\.reassemble_stage\.readout_projects\.(\d+)\.0\.(weight|bias)$")]
    private static partial Regex ReadoutName();

    [GeneratedRegex(@"^neck\.convs\.(\d+)\.weight$")]
    private static partial Regex ConvName();

    [GeneratedRegex(@"^neck\.fusion_stage\.layers\.(\d+)\.(projection|residual_layer([12])\.convolution([12]))\.(weight|bias)$")]
    private static partial Regex FusionName();

    [GeneratedRegex(@"^head\.head\.(\d+)\.(weight|bias)$")]
    private static partial Regex HeadName();
}
