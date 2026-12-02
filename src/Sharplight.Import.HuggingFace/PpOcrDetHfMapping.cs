using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face PP-OCRv5 text detectors (<c>pp_ocrv5_mobile_det</c>, PaddlePaddle's <c>*_safetensors</c> repositories; #725) → canonical <c>pp_ocr_det</c>
/// (documented on <see cref="PpOcrAdapter"/>), weights under <c>det.</c>. The PP-LCNetV3 layers are folded into one convolution each
/// (<see cref="PpOcrHfWeights"/>); the stem's input channels are reversed, because transformers' processor hands the model BGR planes while the graph takes
/// RGB. The recognizer is found as companion: the sibling folder whose name has <c>_rec</c> for <c>_det</c> (also across Hugging Face cache folders).
/// The server detector (HGNetV2 + LKPAN + PFHead) is not supported yet.
/// </summary>
internal sealed partial class PpOcrDetHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => PpOcrAdapter.DetectorArchitecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["pp_ocrv5_mobile_det", "pp_ocrv5_server_det"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if (c.ModelType == "pp_ocrv5_server_det")
        {
            yield return "pp_ocrv5_server_det: the server text detector (HGNetV2 with the LKPAN neck and PFHead) is not supported yet; use PP-OCRv5_mobile_det.";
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

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var processor = PpOcrHfWeights.Processor(c.Directory, [0.406f, 0.456f, 0.485f], [0.225f, 0.224f, 0.229f]);
        var backbone = PpOcrHfWeights.Backbone(c)!.Value;
        var features = backbone.TryGetProperty("out_indices", out var indices)
            ? string.Join(',', indices.EnumerateArray().Select(i => (i.GetInt32() - 1).ToString(CultureInfo.InvariantCulture)))
            : "1,2,3,4";
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "backbone"] = "pp_lcnet_v3",
            [a + "backbone.layers"] = PpOcrHfWeights.LcNetLayout(backbone),
            [a + "backbone.feature_blocks"] = features,
            [a + "neck.upsample"] = c.GetString("interpolate_mode") ?? "nearest",
            [a + "limit_side_len"] = 64,
            [a + "limit_type"] = "min",
            [a + "max_side_limit"] = PpOcrHfWeights.ProcessorInt(c.Directory, "max_side_limit") ?? 4000,
            [PpOcrAdapter.DetectorProcessorKey] = processor,
        };
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new PpOcrHfWeights(tensors, (float)(c.GetDouble("batch_norm_eps") ?? 1e-5));
        weights.LcNet("model.backbone.encoder.", "det.backbone.", reverseStemChannels: true);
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
                weights.Plain(name, rest == "in_conv.weight" ? target + ".weight"
                    : target + rest.Replace("squeeze_excitation_block.conv", ".se.", StringComparison.Ordinal));
            }
            else if (name == "head.conv_down.convolution.weight")
            {
                weights.FoldConv("head.conv_down.convolution", "head.conv_down.norm", "det.head.down");
            }
            else if (name == "head.conv_up.convolution.weight")
            {
                weights.FoldTransposed("head.conv_up.convolution", "head.conv_up.norm", "det.head.up");
            }
            else if (Regex.Match(name, @"^head\.conv_final\.(weight|bias)$") is { Success: true } final)
            {
                weights.Plain(name, "det.head.final." + final.Groups[1].Value);
            }
        }

        return weights.Finish(c.ModelType);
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
