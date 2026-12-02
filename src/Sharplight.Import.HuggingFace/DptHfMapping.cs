using System.Globalization;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face DPT (<c>dpt</c>: DPTForDepthEstimation on its own ViT, e.g. <c>Intel/dpt-large</c>) → canonical <c>dpt_depth</c> (documented on
/// <c>DepthEstimationAdapter</c>). The ViT is mapped by <see cref="VitHfMapping"/> from the checkpoint's own configuration and stored under <c>backbone.</c>;
/// the taps are the encoder's layer outputs without the final norm (<c>tap_norm</c> false), and the class token enters each tap through DPT's
/// <c>project</c> readout. The graph runs on the square input of the stored processor (384 px, <c>keep_aspect_ratio</c> false in the released processors).
/// Not supported: the hybrid models (<c>is_hybrid</c>: a BiT ResNet stem, <c>Intel/dpt-hybrid-midas</c>), DPT on a BEiT / Swin / DINOv2 <c>backbone_config</c>,
/// the <c>add</c> readout, batch norm in the fusion units and the semantic-segmentation head.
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
            yield return "dpt: the hybrid models (BiT ResNet stem) are not supported.";
        }

        if (c.Get("backbone_config") is { ValueKind: System.Text.Json.JsonValueKind.Object } || c.GetString("backbone") is not null)
        {
            yield return "dpt: DPT on a separate backbone (BEiT, Swin, DINOv2) is not supported; only DPT's own ViT.";
        }

        if ((c.GetString("readout_type") ?? "project") is not ("project" or "ignore"))
        {
            yield return $"dpt: readout '{c.GetString("readout_type")}' is not supported.";
        }

        if (c.GetBool("use_batch_norm_in_fusion_residual") == true || c.GetBool("add_projection") == true)
        {
            yield return "dpt: batch norm in the fusion units and the head projection are not supported.";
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
        var md = new Dictionary<string, object>(StringComparer.Ordinal);
        using var backbone = BackboneConfig(c);
        foreach (var (key, value) in _backbone.MapHyperParameters(backbone, options))
        {
            md[key.StartsWith("vit.", StringComparison.Ordinal) ? a + "backbone." + key["vit.".Length..] : key] = value;
        }

        md.Remove(CanonicalKeys.ClassifierLabels);
        md.Remove(CanonicalKeys.ClassifierActivation);
        // backbone_out_indices index the layer outputs (hidden_states[1:]), so layer i's output is the 1-based tap i + 1.
        var outputs = c.Get("backbone_out_indices")!.Value.EnumerateArray().Select(v => v.GetInt32() + 1);
        md[a + "tap_layers"] = string.Join(',', outputs);
        md[a + "tap_norm"] = false;
        md[a + "neck.readout"] = c.GetString("readout_type") ?? "project";
        md[a + "neck.hidden_sizes"] = string.Join(',', c.Get("neck_hidden_sizes")!.Value.EnumerateArray().Select(v => v.GetInt32()));
        md[a + "neck.factors"] = string.Join(',', c.Get("reassemble_factors")!.Value.EnumerateArray().Select(v => v.GetDouble().ToString("R", CultureInfo.InvariantCulture)));
        md[a + "fusion_hidden_size"] = c.Int("fusion_hidden_size");
        md[a + "head.hidden_size"] = c.GetInt("head_hidden_size") ?? c.Int("fusion_hidden_size") / 2;
        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        using var backbone = BackboneConfig(c);
        var inner = tensors.Where(t => t.Key.StartsWith("dpt.", StringComparison.Ordinal)).ToDictionary(t => t.Key["dpt.".Length..], t => t.Value, StringComparer.Ordinal);
        var collector = new HfWeightCollector();
        foreach (var (name, weight) in _backbone.MapWeights(backbone, inner, options))
        {
            collector.Add(weight.As("backbone." + name));
        }

        foreach (var (rawName, tensor) in tensors)
        {
            if (rawName.StartsWith("dpt.", StringComparison.Ordinal) || rawName.StartsWith("auxiliary_head.", StringComparison.Ordinal))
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

        // DPTDepthEstimationHead: conv (0), upsample (1), conv (2), ReLU (3), conv (4), ReLU (5).
        if (HeadName().Match(name) is { Success: true } head)
        {
            string? conv2 = head.Groups[1].Value switch { "0" => "conv1", "2" => "conv2", "4" => "conv3", _ => null };
            return conv2 is null ? null : $"head.{conv2}.{head.Groups[2].Value}";
        }

        return null;
    }

    // The checkpoint's own ViT settings as a plain ViT configuration.
    private static HfConfig BackboneConfig(HfConfig c)
    {
        var node = JsonNode.Parse(c.Root.GetRawText())!.AsObject();
        node["model_type"] = "vit";
        node.Remove("id2label");
        node.Remove("label2id");
        return HfConfig.Parse(node.ToJsonString(), c.Directory);
    }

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
