using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face PP-OCRv5 text detectors (PaddlePaddle's <c>*_safetensors</c> repositories) → canonical <c>pp_ocr_det</c> (documented on
/// <see cref="PpOcrAdapter"/>), weights under <c>det.</c>: <c>pp_ocrv5_mobile_det</c> (#725; PP-LCNetV3 + RSE-FPN + DB head, the PP-LCNetV3 layers folded into one
/// convolution each by <see cref="PpOcrHfWeights"/>), <c>pp_ocrv5_server_det</c> (#804; HGNetV2 + LKPAN with intraclass blocks + PFHead, the three
/// parallel convolutions of each intraclass stage summed into one) and <c>pp_ocrv6_small_det</c> (#860; PP-OCRv6 small and tiny: PP-LCNetV4 + the RSE-FPN
/// whose input convolutions are depthwise k x k (<c>dilated_kernel_size</c>, no dilation) + pointwise to a quarter of the channels + residual SE, the mobile DB head), <c>pp_ocrv6_medium_det</c> (#861; PP-LCNetV4 + the server's LKPAN neck, its projection and lateral convolutions with bias,
/// + the mobile DB head). The stem's input channels are reversed, because transformers' processor hands the model
/// BGR planes while the graph takes RGB. The recognizer is found as companion: the sibling folder whose name has <c>_rec</c> for <c>_det</c> (also across
/// Hugging Face cache folders).
/// </summary>
internal sealed partial class PpOcrDetHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => PpOcrAdapter.DetectorArchitecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["pp_ocrv5_mobile_det", "pp_ocrv5_server_det", "pp_ocrv6_small_det", MediumType];

    private const string MediumType = "pp_ocrv6_medium_det";

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.ModelType == "pp_ocrv5_server_det")
        {
            foreach (var problem in ValidateServer(c))
            {
                yield return problem;
            }
        }
        else if (c.ModelType == MediumType)
        {
            foreach (var problem in ValidateMedium(c))
            {
                yield return problem;
            }
        }
        else if (c.ModelType == "pp_ocrv6_small_det")
        {
            foreach (var problem in ValidateV6(c))
            {
                yield return problem;
            }
        }
        else if (PpOcrHfWeights.Backbone(c) is not { } backbone || backbone.GetProperty("model_type").GetString() != "pp_lcnet_v3")
        {
            yield return "pp_ocrv5_mobile_det: only the PP-LCNetV3 backbone is supported.";
        }
        else if (backbone.TryGetProperty("stem_stride", out var stride) && stride.GetInt32() != 2)
        {
            yield return "pp_ocrv5_mobile_det: only a stride-2 stem is supported.";
        }
    }

    /// <summary>The intraclass block's parallel convolutions, summed per ratio: names <c>{direction}_{ratio}</c> of transformers' module.</summary>
    private static readonly string[] s_intraclassDirections = ["symmetric_conv_long", "vertical_long_to_small_conv", "horizontal_small_to_long_conv"];

    private static readonly string[] s_intraclassRatios = ["longratio", "midratio", "shortratio"];

    private static IEnumerable<string> ValidateV6(HfConfig c)
    {
        string? t = c.ModelType;
        if (PpOcrHfWeights.Backbone(c) is not { } backbone || backbone.GetProperty("model_type").GetString() != "pp_lcnet_v4")
        {
            yield return $"{t}: only the PP-LCNetV4 backbone is supported.";
            yield break;
        }

        foreach (var problem in PpOcrHfWeights.ValidateLcNetV4(t, backbone))
        {
            yield return problem;
        }

        int levels = backbone.TryGetProperty("out_indices", out var indices) ? indices.GetArrayLength() : 4;
        if (levels != 4)
        {
            yield return $"{t}: the RSE-FPN neck takes four backbone blocks, not {levels}.";
        }

        if ((c.GetInt("dilated_kernel_size") ?? 7) % 2 != 1)
        {
            yield return $"{t}: the neck's dilated_kernel_size must be odd.";
        }

        if (c.Root.TryGetProperty("kernel_list", out var kernels) && (kernels.GetArrayLength() != 3 || kernels[0].GetInt32() % 2 != 1 || kernels[1].GetInt32() != 2 || kernels[2].GetInt32() != 2))
        {
            yield return $"{t}: the head's kernel_list must be [odd, 2, 2].";
        }

        string mode = Interpolation(c);
        if (mode != "nearest")
        {
            yield return $"{t}: only nearest upsampling is supported, not '{mode}'.";
        }
    }

    private static IEnumerable<string> ValidateServer(HfConfig c)
    {
        const string t = "pp_ocrv5_server_det";
        if (PpOcrHfWeights.Backbone(c) is not { } backbone || backbone.GetProperty("model_type").GetString() != "hgnet_v2")
        {
            yield return $"{t}: only the HGNetV2 backbone is supported.";
            yield break;
        }

        if (backbone.TryGetProperty("use_learnable_affine_block", out var lab) && lab.ValueKind == JsonValueKind.True)
        {
            yield return $"{t}: learnable affine blocks in an HGNetV2 backbone are not supported.";
        }

        int stages = backbone.TryGetProperty("stage_out_channels", out var outs) ? outs.GetArrayLength() : 4;
        foreach (var problem in ValidateLkpan(c, t, stages))
        {
            yield return problem;
        }
    }

    // PP-OCRv6 medium (#861): PP-LCNetV4 (its out_indices blocks as the stages), the v5 server LKPAN neck and the mobile DB head.
    private static IEnumerable<string> ValidateMedium(HfConfig c)
    {
        const string t = MediumType;
        if (PpOcrHfWeights.Backbone(c) is not { } backbone || backbone.GetProperty("model_type").GetString() != "pp_lcnet_v4")
        {
            yield return $"{t}: only the PP-LCNetV4 backbone is supported.";
            yield break;
        }

        foreach (var problem in PpOcrHfWeights.ValidateLcNetV4(t, backbone))
        {
            yield return problem;
        }

        int stages = backbone.TryGetProperty("out_indices", out var indices) ? indices.GetArrayLength() : 4;
        foreach (var problem in ValidateLkpan(c, t, stages))
        {
            yield return problem;
        }
    }

    // The LKPAN neck with intraclass blocks (#804) and the DB head's kernels, shared by the v5 server and v6 medium detectors.
    private static IEnumerable<string> ValidateLkpan(HfConfig c, string t, int stages)
    {
        if (stages != 4)
        {
            yield return $"{t}: the LKPAN neck takes four backbone stages, not {stages}.";
        }

        if ((c.GetInt("intraclass_block_number") ?? stages) != stages)
        {
            yield return $"{t}: one intraclass block per backbone stage is supported, not {c.GetInt("intraclass_block_number")}.";
        }

        if (!c.Root.TryGetProperty("scale_factor_list", out var scales) || scales.GetArrayLength() != stages)
        {
            yield return $"{t}: scale_factor_list must list one factor per stage.";
        }

        string mode = Interpolation(c);
        if (mode != "nearest")
        {
            yield return $"{t}: only nearest upsampling is supported, not '{mode}'.";
        }

        if (c.Root.TryGetProperty("kernel_list", out var kernels) && (kernels.GetArrayLength() != 3 || kernels[0].GetInt32() % 2 != 1 || kernels[1].GetInt32() != 2 || kernels[2].GetInt32() != 2))
        {
            yield return $"{t}: the head's kernel_list must be [odd, 2, 2].";
        }

        if (!c.Root.TryGetProperty("intraclass_block_config", out var intra) || intra.ValueKind != JsonValueKind.Object)
        {
            yield return $"{t}: config.json has no intraclass_block_config.";
            yield break;
        }

        foreach (var key in new[] { "reduce_channel", "return_channel" })
        {
            if (!intra.TryGetProperty(key, out var v) || v.GetArrayLength() != 3 || v[0].GetInt32() != 1 || v[1].GetInt32() != 1 || v[2].GetInt32() != 0)
            {
                yield return $"{t}: intraclass {key} must be a 1 x 1 convolution [1, 1, 0].";
            }
        }

        foreach (var direction in s_intraclassDirections)
        {
            foreach (var ratio in s_intraclassRatios)
            {
                string key = direction + "_" + ratio;
                if (!intra.TryGetProperty(key, out var v) || !Centred(v))
                {
                    yield return $"{t}: intraclass {key} must be a stride-1 convolution with centred padding.";
                }
            }
        }
    }

    // [[kh, kw], [1, 1], [(kh - 1) / 2, (kw - 1) / 2]] with odd kernels: a "same" convolution whose kernel can be added into a larger one at its centre.
    private static bool Centred(JsonElement v)
    {
        if (v.ValueKind != JsonValueKind.Array || v.GetArrayLength() != 3 || v[0].ValueKind != JsonValueKind.Array || v[1].ValueKind != JsonValueKind.Array || v[2].ValueKind != JsonValueKind.Array)
        {
            return false;
        }

        int kh = v[0][0].GetInt32();
        int kw = v[0][1].GetInt32();
        return kh % 2 == 1 && kw % 2 == 1 && v[1][0].GetInt32() == 1 && v[1][1].GetInt32() == 1 && v[2][0].GetInt32() == (kh - 1) / 2 && v[2][1].GetInt32() == (kw - 1) / 2;
    }

    private static string Interpolation(HfConfig c) => c.GetString("interpolate_mode") ?? c.GetString("upsample_mode") ?? "nearest";

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var processor = PpOcrHfWeights.Processor(c.Directory, [0.406f, 0.456f, 0.485f], [0.225f, 0.224f, 0.229f]);
        var backbone = PpOcrHfWeights.Backbone(c)!.Value;
        // PaddleOCR's pipeline (and the model card's ocr_pipeline.py) runs both detectors at limit_side_len 64 / limit_type "min", whatever the processor lists.
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "limit_side_len"] = 64,
            [a + "limit_type"] = "min",
            [a + "max_side_limit"] = PpOcrHfWeights.ProcessorInt(c.Directory, "max_side_limit") ?? 4000,
            [PpOcrAdapter.DetectorProcessorKey] = processor,
        };
        if (c.ModelType is "pp_ocrv5_server_det" or MediumType)
        {
            if (c.ModelType == MediumType)
            {
                PpOcrHfWeights.LcNetV4Metadata(backbone, a, md);
                md[a + "backbone.feature_blocks"] = FeatureBlocks(backbone);
                md[a + "head"] = "db";
            }
            else
            {
                PpOcrHfWeights.HgNetMetadata(backbone, a, md);
            }

            md[a + "neck"] = "lkpan";
            md[a + "neck.upsample"] = Interpolation(c);
            md[a + "neck.scale_factors"] = string.Join(',', c.Root.GetProperty("scale_factor_list").EnumerateArray().Select(v => v.GetInt32().ToString(CultureInfo.InvariantCulture)));
            md[a + "head.scale_factor"] = c.GetInt("scale_factor") ?? 2;
            return md;
        }

        if (c.ModelType == "pp_ocrv6_small_det")
        {
            PpOcrHfWeights.LcNetV4Metadata(backbone, a, md);
            md[a + "neck"] = "rse_fpn_dw";
        }
        else
        {
            md[a + "backbone"] = "pp_lcnet_v3";
            md[a + "backbone.layers"] = PpOcrHfWeights.LcNetLayout(backbone);
        }

        md[a + "backbone.feature_blocks"] = FeatureBlocks(backbone);
        md[a + "neck.upsample"] = c.GetString("interpolate_mode") ?? "nearest";
        return md;
    }

    // The backbone's out_indices (1-based stages after the stem) as block indices of the backbone builders' outputs.
    private static string FeatureBlocks(JsonElement backbone)
        => backbone.TryGetProperty("out_indices", out var indices)
            ? string.Join(',', indices.EnumerateArray().Select(i => (i.GetInt32() - 1).ToString(CultureInfo.InvariantCulture)))
            : "1,2,3,4";

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new PpOcrHfWeights(tensors, (float)(c.GetDouble("batch_norm_eps") ?? 1e-5));
        if (c.ModelType is "pp_ocrv6_small_det" or MediumType)
        {
            weights.LcNetV4("model.backbone.encoder.", "det.backbone.", reverseStemChannels: true);
        }
        else
        {
            weights.LcNet("model.backbone.encoder.", "det.backbone.", reverseStemChannels: true);
        }
        if (c.ModelType == "pp_ocrv5_server_det")
        {
            MapServer(weights, tensors);
            return weights.Finish(c.ModelType);
        }

        if (c.ModelType == MediumType)
        {
            MapLkpan(weights, tensors);
        }

        foreach (var (name, _) in tensors)
        {
            if (weights.Consumed(name))
            {
                continue;
            }

            if (Regex.Match(name, @"^model\.layer\.(\d+)\.(weight|bias)$") is { Success: true } layer)
            {
                weights.Plain(name, $"det.layer.{layer.Groups[1].Value}.{layer.Groups[2].Value}");
            }
            else if (Regex.Match(name, @"^model\.neck\.(insert|input)_conv\.(\d+)\.(.+)$") is { Success: true } neck)
            {
                string target = $"det.neck.{neck.Groups[1].Value}.{neck.Groups[2].Value}";
                string rest = neck.Groups[3].Value;
                // v5: in_conv + squeeze_excitation_block; v6 input convolutions: depthwise_convolution, pointwise_convolution + squeeze_excitation_module.
                weights.Plain(name, rest == "in_conv.weight" ? target + ".weight"
                    : rest.StartsWith("depthwise_convolution.", StringComparison.Ordinal) ? target + ".dw." + rest["depthwise_convolution.".Length..]
                    : rest == "pointwise_convolution.weight" ? target + ".pw.weight"
                    : target + rest.Replace("squeeze_excitation_block.conv", ".se.", StringComparison.Ordinal).Replace("squeeze_excitation_module.conv", ".se.", StringComparison.Ordinal));
            }
            else if (name == "head.conv_down.convolution.weight")
            {
                weights.ConvNorm("head.conv_down.convolution", "head.conv_down.norm", "det.head.down");
            }
            else if (name == "head.conv_up.convolution.weight")
            {
                weights.TransposedNorm("head.conv_up.convolution", "head.conv_up.norm", "det.head.up");
            }
            else if (Regex.Match(name, @"^head\.conv_final\.(weight|bias)$") is { Success: true } final)
            {
                weights.Plain(name, "det.head.final." + final.Groups[1].Value);
            }
        }

        return weights.Finish(c.ModelType);
    }

    // HGNetV2, the LKPAN neck and the PFHead.
    private static void MapServer(PpOcrHfWeights weights, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        weights.HgNet("det.backbone.", reverseStemChannels: true);
        MapLkpan(weights, tensors);
        foreach (var (name, _) in tensors)
        {
            if (weights.Consumed(name))
            {
                continue;
            }

            if (name == "head.binarize_head.conv_down.convolution.weight")
            {
                weights.ConvNorm("head.binarize_head.conv_down.convolution", "head.binarize_head.conv_down.norm", "det.head.down");
            }
            else if (name == "head.binarize_head.conv_up.convolution.weight")
            {
                weights.TransposedNorm("head.binarize_head.conv_up.convolution", "head.binarize_head.conv_up.norm", "det.head.up");
            }
            else if (Regex.Match(name, @"^head\.binarize_head\.conv_final\.(weight|bias)$") is { Success: true } final)
            {
                weights.Plain(name, "det.head.final." + final.Groups[1].Value);
            }
            else if (name == "head.local_refinement_module.convolution_backbone.convolution.weight")
            {
                weights.ConvNorm("head.local_refinement_module.convolution_backbone.convolution", "head.local_refinement_module.convolution_backbone.norm", "det.head.refine");
            }
            else if (Regex.Match(name, @"^head\.local_refinement_module\.convolution_final\.(weight|bias)$") is { Success: true } refine)
            {
                weights.Plain(name, "det.head.refine_final." + refine.Groups[1].Value);
            }
        }
    }

    // The LKPAN neck: adjust / project / down / lateral convolutions (v5 server: no biases; v6 medium, #861: project and lateral with bias) and the
    // intraclass blocks.
    private static void MapLkpan(PpOcrHfWeights weights, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var neckConvs = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["input_channel_adjustment_convolution"] = "adjust",
            ["input_feature_projection_convolution"] = "project",
            ["path_aggregation_head_convolution"] = "down",
            ["path_aggregation_lateral_convolution"] = "lateral",
        };
        foreach (var (name, _) in tensors)
        {
            if (weights.Consumed(name))
            {
                continue;
            }

            if (Regex.Match(name, @"^model\.neck\.(\w+)\.(\d+)\.(weight|bias)$") is { Success: true } neck && neckConvs.TryGetValue(neck.Groups[1].Value, out var kind))
            {
                weights.Plain(name, $"det.neck.{kind}.{neck.Groups[2].Value}.{neck.Groups[3].Value}");
            }
            else if (Regex.Match(name, @"^model\.neck\.intraclass_blocks\.(\d+)\.conv_reduce_channel\.weight$") is { Success: true } reduce)
            {
                string block = $"model.neck.intraclass_blocks.{reduce.Groups[1].Value}.";
                string target = $"det.neck.intra.{reduce.Groups[1].Value}.";
                weights.Plain(block + "conv_reduce_channel.weight", target + "reduce.weight");
                weights.Plain(block + "conv_reduce_channel.bias", target + "reduce.bias");
                for (int r = 0; r < s_intraclassRatios.Length; r++)
                {
                    weights.SumConvs([.. s_intraclassDirections.Select(d => $"{block}{d}_{s_intraclassRatios[r]}")], target + "conv." + r);
                }

                weights.ConvNorm(block + "conv_final.convolution", block + "conv_final.norm", target + "final");
            }
        }
    }

    /// <summary>
    /// The recognizer beside the detector (the folder whose name has <c>_rec</c> where the detector's has <c>_det</c>) and, when one is there, a text-line
    /// orientation classifier (a sibling folder named <c>*textline_ori*</c>, #806), as PaddleOCR's pipeline uses one by default.
    /// </summary>
    /// <param name="directory">The detector's folder.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string directory)
    {
        var companions = new Dictionary<string, string>();
        if (PpOcrHfWeights.Sibling(directory) is { } recognizer)
        {
            companions[AuxiliaryRoles.TextRecognizer] = recognizer;
        }

        if (PpOcrHfWeights.OrientationClassifier(directory) is { } orientation)
        {
            companions[AuxiliaryRoles.TextLineOrientation] = orientation;
        }

        return companions;
    }
}
