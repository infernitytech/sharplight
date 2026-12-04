using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face Mask2Former (<c>mask2former</c>: Mask2FormerForUniversalSegmentation on a Swin backbone, e.g. <c>facebook/mask2former-swin-tiny-ade-semantic</c>,
/// or on transformers' ResNet backbone, #790) → canonical <c>mask2former</c> (documented on <c>Mask2FormerAdapter</c>), run as a semantic segmenter. The
/// cross-attention's packed <c>in_proj</c> is split into q / k / v rows; the Swin relative position indices and the loss weights are not read; the ResNet's
/// batch norms are folded into its convolutions. The processor (a fixed square resize, 384 px in the released checkpoints) and the class names are stored
/// as canonical metadata. DiNAT backbones (#971) have no public Mask2Former checkpoint and are tested on random ones (<c>tools/make-tiny-mask2former-dinat.py</c>). Not supported: ResNets that downsample in the first stage or use another activation than ReLU, absolute
/// position embeddings in the Swin, pre-norm decoders and input projections in the transformer module. Every checkpoint (semantic, instance, panoptic: config.json does not say which)
/// gets the semantic graph and the per-query graph, so all three outputs work (<c>Sharplight.Vision.IUniversalSegmenter</c>).
/// </summary>
internal sealed partial class Mask2FormerHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => "mask2former";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["mask2former"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.Get("backbone_config") is not { ValueKind: JsonValueKind.Object } backbone
            || !backbone.TryGetProperty("model_type", out var type) || type.GetString() is not ("swin" or "resnet" or "dinat"))
        {
            yield return "mask2former: only Swin, ResNet and DiNAT backbones are supported.";
            yield break;
        }

        if (type.GetString() == "resnet")
        {
            foreach (string problem in ValidateResNet(backbone))
            {
                yield return problem;
            }
        }

        if (type.GetString() == "dinat")
        {
            foreach (string problem in ValidateDinat(backbone, "mask2former"))
            {
                yield return problem;
            }
        }

        if (backbone.TryGetProperty("use_absolute_embeddings", out var absolute) && absolute.ValueKind == JsonValueKind.True)
        {
            yield return "mask2former: Swin absolute position embeddings are not supported.";
        }

        if (c.GetBool("pre_norm") == true)
        {
            yield return "mask2former: pre-norm decoder layers are not supported.";
        }

        if (c.GetBool("enforce_input_projection") == true || (c.GetInt("hidden_dim") ?? 256) != (c.GetInt("feature_size") ?? 256))
        {
            yield return "mask2former: input projections in the transformer module (hidden_dim != feature_size) are not supported.";
        }

        if ((c.GetInt("common_stride") ?? 4) != 4 || Ints(c, "feature_strides") is { } strides && !strides.SequenceEqual([4, 8, 16, 32]))
        {
            yield return "mask2former: only feature strides 4, 8, 16, 32 with a common stride of 4 are supported.";
        }
    }

    /// <summary>The problems of a DiNAT <c>backbone_config</c> (Mask2Former and OneFormer).</summary>
    internal static IEnumerable<string> ValidateDinat(JsonElement backbone, string owner)
    {
        foreach (string problem in DinatHfMapping.ValidateBackbone(backbone, owner))
        {
            yield return problem;
        }

        if (backbone.TryGetProperty("out_features", out var outputs) && outputs.ValueKind == JsonValueKind.Array
            && !outputs.EnumerateArray().Select(v => v.GetString()).SequenceEqual(["stage1", "stage2", "stage3", "stage4"]))
        {
            yield return $"{owner}: the DiNAT backbone must return all four stages (out_features stage1..stage4).";
        }
    }

    private static IEnumerable<string> ValidateResNet(JsonElement backbone)
    {
        if (backbone.TryGetProperty("hidden_act", out var act) && act.GetString() != "relu")
        {
            yield return $"mask2former: ResNet activation '{act.GetString()}' is not supported (relu only).";
        }

        if (backbone.TryGetProperty("downsample_in_first_stage", out var first) && first.ValueKind == JsonValueKind.True)
        {
            yield return "mask2former: ResNets that downsample in the first stage are not supported.";
        }

        if (backbone.TryGetProperty("layer_type", out var layer) && layer.GetString() is not ("basic" or "bottleneck"))
        {
            yield return $"mask2former: ResNet layer type '{layer.GetString()}' is not supported.";
        }

        if (backbone.TryGetProperty("out_features", out var outputs) && outputs.ValueKind == JsonValueKind.Array
            && !outputs.EnumerateArray().Select(v => v.GetString()).SequenceEqual(["stage1", "stage2", "stage3", "stage4"]))
        {
            yield return "mask2former: the ResNet backbone must return all four stages (out_features stage1..stage4).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var processor = HfImageProcessorConfig.Read(c.Directory, 384);
        var backbone = c.Get("backbone_config")!.Value;
        string List(JsonElement e, string key) => string.Join(',', e.GetProperty(key).EnumerateArray().Select(v => v.GetInt32()));
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "image_size"] = HfImageProcessorConfig.InputSize(processor, 384),
            [a + "hidden_size"] = c.GetInt("hidden_dim") ?? 256,
            [a + "mask_feature_size"] = c.GetInt("mask_feature_size") ?? 256,
            [a + "head_count"] = c.GetInt("num_attention_heads") ?? 8,
            [a + "pixel.layer_count"] = c.GetInt("encoder_layers") ?? 6,
            [a + "pixel.ffn_hidden_size"] = c.GetInt("encoder_feedforward_dim") ?? 1024,
            [a + "pixel.point_count"] = 4,
            [a + "decoder.layer_count"] = (c.GetInt("decoder_layers") ?? 10) - 1,
            [a + "decoder.ffn_hidden_size"] = c.GetInt("dim_feedforward") ?? 2048,
            [a + "query_count"] = c.GetInt("num_queries") ?? 100,
            [CanonicalKeys.ImageProcessor] = processor.ToJson().ToJsonString(),
        };
        if (IsResNet(c))
        {
            md[a + "backbone.type"] = "resnet";
            md[a + "backbone.depths"] = backbone.TryGetProperty("depths", out _) ? List(backbone, "depths") : "3,4,6,3";
            md[a + "backbone.bottleneck"] = !backbone.TryGetProperty("layer_type", out var layer) || layer.GetString() == "bottleneck";
            md[a + "backbone.stride_in_first_conv"] = backbone.TryGetProperty("downsample_in_bottleneck", out var inBottleneck) && inBottleneck.ValueKind == JsonValueKind.True;
        }
        else if (IsDinat(c))
        {
            md[a + "backbone.type"] = "dinat";
            DinatHfMapping.BackboneHyperParameters(backbone, a + "backbone.", "norm_eps", md);
        }
        else
        {
            md[a + "backbone.embed_dim"] = backbone.GetProperty("embed_dim").GetInt32();
            md[a + "backbone.depths"] = List(backbone, "depths");
            md[a + "backbone.head_counts"] = List(backbone, "num_heads");
            md[a + "backbone.window"] = backbone.GetProperty("window_size").GetInt32();
            md[a + "backbone.norm_eps"] = backbone.TryGetProperty("layer_norm_eps", out var eps) ? eps.GetSingle() : 1e-5f;
        }

        if (c.Get("id2label") is { ValueKind: JsonValueKind.Object } map)
        {
            md[CanonicalKeys.ClassifierLabels] = map.EnumerateObject()
                .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: (p.Value.GetString() ?? "").Trim()))
                .OrderBy(p => p.Index).Select(p => p.Label).ToArray();
        }

        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        bool resnet = IsResNet(c);
        bool dinat = IsDinat(c);
        foreach (var (rawName, tensor) in tensors)
        {
            if (rawName.EndsWith(".relative_position_index", StringComparison.Ordinal) || rawName == "criterion.empty_weight")
            {
                continue;
            }

            if (resnet && rawName.StartsWith(Backbone, StringComparison.Ordinal))
            {
                MapResNet(rawName[Backbone.Length..], rawName, tensors, collector);
                continue;
            }

            var info = tensor.ToWeightInfo();
            if (CrossInProjName().Match(rawName) is { Success: true } inProj)
            {
                string p = $"decoder.layers.{inProj.Groups[1].Value}.cross_attn.";
                long d = info.Shape[0].Fixed / 3;
                bool bias = inProj.Groups[2].Value == "bias";
                string[] parts = ["q", "k", "v"];
                for (int i = 0; i < 3; i++)
                {
                    string name = p + parts[i] + (bias ? ".bias" : ".weight");
                    var slice = info.RowSlice(name, i * d, d);
                    collector.Add(bias ? WeightTransforms.Plain(slice, name) : slice);
                }

                continue;
            }

            string? canonical = Rename(rawName, dinat);
            if (canonical is null)
            {
                collector.AddUnmapped(rawName);
                continue;
            }

            collector.Add(info.Shape.Rank == 1 ? WeightTransforms.Plain(info, canonical) : info.As(canonical));
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    private const string Backbone = "model.pixel_level_module.encoder.";

    /// <summary>Whether the checkpoint's backbone is a DiNAT (<c>backbone_config.model_type</c> <c>dinat</c>).</summary>
    internal static bool IsDinat(HfConfig c)
        => c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } backbone && backbone.TryGetProperty("model_type", out var type) && type.GetString() == "dinat";

    /// <summary>The canonical name of a backbone weight (the part after <c>model.pixel_level_module.encoder.</c>) of a Swin or DiNAT backbone.</summary>
    internal static string? BackboneName(string name, bool dinat)
        => dinat ? DinatHfMapping.BackboneName(name) is { } n ? "backbone." + n : null : SwinName(name);

    private static bool IsResNet(HfConfig c)
        => c.Get("backbone_config") is { ValueKind: JsonValueKind.Object } backbone && backbone.TryGetProperty("model_type", out var type) && type.GetString() == "resnet";

    // transformers' ResNetBackbone: embedder.embedder.{convolution,normalization}, encoder.stages.{s}.layers.{b}.{layer.{k},shortcut}.{convolution,normalization};
    // every convolution is bias-free and followed by a batch norm (eps 1e-5), folded here into the canonical ResNetBackbone's conv weight + bias.
    private static void MapResNet(string name, string rawName, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HfWeightCollector collector)
    {
        if (name.Contains(".normalization.", StringComparison.Ordinal))
        {
            return;
        }

        string? canonical = null;
        if (name == "embedder.embedder.convolution.weight")
        {
            canonical = "backbone.stem.0";
        }
        else if (ResNetConvName().Match(name) is { Success: true } conv)
        {
            string block = $"backbone.stages.{conv.Groups[1].Value}.{conv.Groups[2].Value}.";
            canonical = block + (conv.Groups[3].Value == "shortcut"
                ? "short"
                : "conv" + (int.Parse(conv.Groups[4].Value, CultureInfo.InvariantCulture) + 1).ToString(CultureInfo.InvariantCulture));
        }

        if (canonical is null)
        {
            collector.AddUnmapped(rawName);
            return;
        }

        string norm = rawName[..^"convolution.weight".Length] + "normalization";
        WeightInfo T(string suffix) => tensors[norm + suffix].ToWeightInfo();
        var (w, b) = HfBatchNormFolding.Fold(tensors[rawName].ToWeightInfo(), T(".weight"), T(".bias"), T(".running_mean"), T(".running_var"), 1e-5f, canonical);
        collector.Add(w);
        collector.Add(b);
    }

    private static int[]? Ints(HfConfig c, string key)
        => c.Get(key) is { ValueKind: JsonValueKind.Array } v ? [.. v.EnumerateArray().Select(x => x.GetInt32())] : null;

    private static string? Rename(string name, bool dinat)
    {
        const string Swin = "model.pixel_level_module.encoder.";
        const string Pixel = "model.pixel_level_module.decoder.";
        const string Transformer = "model.transformer_module.";
        if (name.StartsWith("class_predictor.", StringComparison.Ordinal))
        {
            return "class_head." + name["class_predictor.".Length..];
        }

        if (name.StartsWith(Swin, StringComparison.Ordinal))
        {
            return BackboneName(name[Swin.Length..], dinat);
        }

        if (name.StartsWith(Pixel, StringComparison.Ordinal))
        {
            return PixelName(name[Pixel.Length..]);
        }

        return name.StartsWith(Transformer, StringComparison.Ordinal) ? DecoderName(name[Transformer.Length..]) : null;
    }

    internal static string? SwinName(string name)
    {
        switch (name)
        {
            case "embeddings.patch_embeddings.projection.weight" or "embeddings.patch_embeddings.projection.bias":
                return "backbone.patch_embed." + name[(name.LastIndexOf('.') + 1)..];
            case "embeddings.norm.weight" or "embeddings.norm.bias":
                return "backbone.patch_norm." + name[(name.LastIndexOf('.') + 1)..];
        }

        if (StageNormName().Match(name) is { Success: true } norm)
        {
            return $"backbone.norms.{int.Parse(norm.Groups[1].Value, CultureInfo.InvariantCulture) - 1}.{norm.Groups[2].Value}";
        }

        if (MergeName().Match(name) is { Success: true } merge)
        {
            return $"backbone.layers.{merge.Groups[1].Value}.merge.{merge.Groups[2].Value}";
        }

        if (BlockName().Match(name) is not { Success: true } block)
        {
            return null;
        }

        string module = block.Groups[3].Value switch
        {
            "layernorm_before" => "norm1",
            "layernorm_after" => "norm2",
            "attention.self.query" => "attn.q",
            "attention.self.key" => "attn.k",
            "attention.self.value" => "attn.v",
            "attention.output.dense" => "attn.o",
            "intermediate.dense" => "mlp.up",
            "output.dense" => "mlp.down",
            "attention.self" when block.Groups[4].Value == "relative_position_bias_table" => "attn",
            _ => "",
        };
        return module.Length == 0 ? null : $"backbone.layers.{block.Groups[1].Value}.blocks.{block.Groups[2].Value}.{module}.{block.Groups[4].Value}";
    }

    internal static string? PixelName(string name)
    {
        if (name == "level_embed")
        {
            return "pixel.level_embed";
        }

        if (name.StartsWith("mask_projection.", StringComparison.Ordinal))
        {
            return "pixel.mask_proj." + name["mask_projection.".Length..];
        }

        if (InputProjectionName().Match(name) is { Success: true } proj)
        {
            return $"pixel.input_proj.{proj.Groups[1].Value}.{(proj.Groups[2].Value == "0" ? "conv" : "norm")}.{proj.Groups[3].Value}";
        }

        if (FpnName().Match(name) is { Success: true } fpn)
        {
            int level = int.Parse(fpn.Groups[2].Value, CultureInfo.InvariantCulture) - 1;
            return $"pixel.{(fpn.Groups[1].Value == "adapter" ? "lateral" : "output")}.{level}.{(fpn.Groups[3].Value == "0" ? "conv" : "norm")}.{fpn.Groups[4].Value}";
        }

        if (EncoderLayerName().Match(name) is not { Success: true } layer)
        {
            return null;
        }

        string module = layer.Groups[2].Value switch
        {
            "self_attn.sampling_offsets" => "attn.sampling_offsets",
            "self_attn.attention_weights" => "attn.attention_weights",
            "self_attn.value_proj" => "attn.value_proj",
            "self_attn.output_proj" => "attn.output_proj",
            "self_attn_layer_norm" => "attn_norm",
            "fc1" => "fc1",
            "fc2" => "fc2",
            "final_layer_norm" => "ffn_norm",
            _ => "",
        };
        return module.Length == 0 ? null : $"pixel.layers.{layer.Groups[1].Value}.{module}.{layer.Groups[3].Value}";
    }

    private static string? DecoderName(string name)
    {
        switch (name)
        {
            case "queries_embedder.weight":
                return "decoder.query_embed";
            case "queries_features.weight":
                return "decoder.query_feat";
            case "level_embed.weight":
                return "decoder.level_embed";
            case "decoder.layernorm.weight" or "decoder.layernorm.bias":
                return "decoder.norm." + name[(name.LastIndexOf('.') + 1)..];
        }

        if (MaskEmbedName().Match(name) is { Success: true } embed)
        {
            return $"decoder.mask_embed.{embed.Groups[1].Value}.{embed.Groups[2].Value}";
        }

        if (DecoderLayerName().Match(name) is not { Success: true } layer)
        {
            return null;
        }

        string module = layer.Groups[2].Value switch
        {
            "self_attn.q_proj" => "self_attn.q",
            "self_attn.k_proj" => "self_attn.k",
            "self_attn.v_proj" => "self_attn.v",
            "self_attn.out_proj" => "self_attn.o",
            "self_attn_layer_norm" => "self_norm",
            "cross_attn.out_proj" => "cross_attn.o",
            "cross_attn_layer_norm" => "cross_norm",
            "fc1" => "fc1",
            "fc2" => "fc2",
            "final_layer_norm" => "ffn_norm",
            _ => "",
        };
        return module.Length == 0 ? null : $"decoder.layers.{layer.Groups[1].Value}.{module}.{layer.Groups[3].Value}";
    }

    [GeneratedRegex(@"^encoder\.stages\.(\d+)\.layers\.(\d+)\.(layer\.(\d+)|shortcut)\.convolution\.weight$")]
    private static partial Regex ResNetConvName();

    [GeneratedRegex(@"^model\.transformer_module\.decoder\.layers\.(\d+)\.cross_attn\.in_proj_(weight|bias)$")]
    private static partial Regex CrossInProjName();

    [GeneratedRegex(@"^hidden_states_norms\.stage(\d+)\.(weight|bias)$")]
    private static partial Regex StageNormName();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.downsample\.(norm\.weight|norm\.bias|reduction\.weight)$")]
    private static partial Regex MergeName();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.blocks\.(\d+)\.(.+)\.(weight|bias|relative_position_bias_table)$")]
    private static partial Regex BlockName();

    [GeneratedRegex(@"^input_projections\.(\d+)\.([01])\.(weight|bias)$")]
    private static partial Regex InputProjectionName();

    [GeneratedRegex(@"^(adapter|layer)_(\d+)\.([01])\.(weight|bias)$")]
    private static partial Regex FpnName();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex EncoderLayerName();

    [GeneratedRegex(@"^decoder\.mask_predictor\.mask_embedder\.(\d+)\.0\.(weight|bias)$")]
    private static partial Regex MaskEmbedName();

    [GeneratedRegex(@"^decoder\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex DecoderLayerName();
}
