using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face PP-OCRv5 text-line recognizers (<c>pp_ocrv5_mobile_rec</c> on PP-LCNetV3, <c>pp_ocrv5_server_rec</c> on HGNetV2; #725) → canonical
/// <c>pp_ocr_rec</c> (documented on <see cref="PpOcrAdapter"/>), weights under <c>rec.</c>, the character list from <c>preprocessor_config.json</c>.
/// Convolutions are stored with their batch norms folded; the SVTR blocks keep transformers' tensors.
/// </summary>
internal sealed partial class PpOcrRecHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => PpOcrAdapter.RecognizerArchitecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["pp_ocrv5_mobile_rec", "pp_ocrv5_server_rec"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        string? type = PpOcrHfWeights.Backbone(c)?.GetProperty("model_type").GetString();
        if (type is not ("pp_lcnet_v3" or "hgnet_v2"))
        {
            yield return $"{c.ModelType}: backbone '{type}' is not supported (PP-LCNetV3 or HGNetV2).";
        }
        else if (type == "hgnet_v2" && PpOcrHfWeights.Backbone(c)!.Value.TryGetProperty("use_learnable_affine_block", out var lab) && lab.ValueKind == JsonValueKind.True)
        {
            yield return $"{c.ModelType}: learnable affine blocks in an HGNetV2 backbone are not supported.";
        }

        if (PpOcrHfWeights.Characters(c.Directory) is null)
        {
            yield return $"{c.ModelType}: preprocessor_config.json has no character_list.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var backbone = PpOcrHfWeights.Backbone(c)!.Value;
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "svtr.depth"] = c.GetInt("depth") ?? 2,
            [a + "svtr.heads"] = c.GetInt("num_attention_heads") ?? 8,
            [a + "svtr.eps"] = (float)(c.GetDouble("layer_norm_eps") ?? 1e-6),
            [a + "svtr.activation"] = c.GetString("hidden_act") ?? "silu",
            [a + "pool"] = "3,2",
            [a + "height"] = PpOcrHfWeights.ProcessorSize(c.Directory, "size", "height") ?? 48,
            [a + "width"] = PpOcrHfWeights.ProcessorSize(c.Directory, "size", "width") ?? 320,
            [a + "max_width"] = PpOcrHfWeights.ProcessorInt(c.Directory, "max_image_width") ?? 3200,
            [PpOcrAdapter.CharactersKey] = PpOcrHfWeights.Characters(c.Directory)!,
            [PpOcrAdapter.RecognizerProcessorKey] = PpOcrHfWeights.Processor(c.Directory, [0.5f, 0.5f, 0.5f], [0.5f, 0.5f, 0.5f]),
        };
        if (backbone.GetProperty("model_type").GetString() == "pp_lcnet_v3")
        {
            md[a + "backbone"] = "pp_lcnet_v3";
            md[a + "backbone.layers"] = PpOcrHfWeights.LcNetLayout(backbone);
        }
        else
        {
            md[a + "backbone"] = "hgnet_v2";
            foreach (var (key, property) in s_hgNetTables)
            {
                if (backbone.TryGetProperty(property, out var values))
                {
                    md[a + "backbone." + key] = string.Join(',', values.EnumerateArray().Select(v => v.ValueKind switch
                    {
                        JsonValueKind.True => "1",
                        JsonValueKind.False => "0",
                        _ => v.GetInt32().ToString(CultureInfo.InvariantCulture),
                    }));
                }
            }

            md[a + "backbone.stem_strides"] = PpOcrHfWeights.Strides(backbone, "stem_strides", "2,1,1,2,1");
            md[a + "backbone.downsample_strides"] = PpOcrHfWeights.Strides(backbone, "stage_downsample_strides", "2,2,2,2");
        }

        return md;
    }

    private static readonly (string Key, string Property)[] s_hgNetTables =
    [
        ("stem_channels", "stem_channels"), ("stage_in_channels", "stage_in_channels"), ("stage_mid_channels", "stage_mid_channels"),
        ("stage_out_channels", "stage_out_channels"), ("stage_blocks", "stage_num_blocks"), ("stage_layers", "stage_numb_of_layers"),
        ("stage_downsample", "stage_downsample"), ("stage_light", "stage_light_block"), ("stage_kernels", "stage_kernel_size"),
    ];

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new PpOcrHfWeights(tensors, (float)(c.GetDouble("batch_norm_eps") ?? 1e-5));
        weights.LcNet("model.backbone.encoder.", "rec.backbone.", reverseStemChannels: false);
        foreach (var (name, _) in tensors)
        {
            if (weights.Consumed(name))
            {
                continue;
            }

            if (HgNetConv(name) is { } hg)
            {
                weights.FoldConv(hg.Conv, hg.Norm, hg.Canonical);
            }
            else if (Regex.Match(name, @"^head\.encoder\.conv_block\.(\d+)\.convolution\.weight$") is { Success: true } conv)
            {
                string path = $"head.encoder.conv_block.{conv.Groups[1].Value}";
                weights.FoldConv(path + ".convolution", path + ".normalization", $"rec.svtr.conv.{conv.Groups[1].Value}");
            }
            else if (Regex.Match(name, @"^head\.encoder\.svtr_block\.(\d+)\.(.+)\.(weight|bias)$") is { Success: true } block
                     && s_svtrModules.TryGetValue(block.Groups[2].Value, out var module))
            {
                weights.Plain(name, $"rec.svtr.blocks.{block.Groups[1].Value}.{module}.{block.Groups[3].Value}");
            }
            else if (Regex.Match(name, @"^head\.encoder\.norm\.(weight|bias)$") is { Success: true } norm)
            {
                weights.Plain(name, "rec.svtr.norm." + norm.Groups[1].Value);
            }
            else if (Regex.Match(name, @"^head\.head\.(weight|bias)$") is { Success: true } head)
            {
                weights.Plain(name, "rec.head." + head.Groups[1].Value);
            }
        }

        return weights.Finish(c.ModelType);
    }

    private static readonly Dictionary<string, string> s_svtrModules = new(StringComparer.Ordinal)
    {
        ["layer_norm1"] = "norm1",
        ["layer_norm2"] = "norm2",
        ["self_attn.qkv"] = "qkv",
        ["self_attn.projection"] = "proj",
        ["mlp.fc1"] = "fc1",
        ["mlp.fc2"] = "fc2",
    };

    // An HGNetV2 convolution weight of transformers' backbone: its batch norm and the canonical name (as HgNetV2Backbone reads it).
    private static (string Conv, string Norm, string Canonical)? HgNetConv(string name)
    {
        if (!name.EndsWith(".convolution.weight", StringComparison.Ordinal))
        {
            return null;
        }

        string conv = name[..^".weight".Length];
        string norm = conv[..^".convolution".Length] + ".normalization";
        if (Regex.Match(name, @"^model\.backbone\.embedder\.(stem\w+)\.convolution\.weight$") is { Success: true } stem)
        {
            return (conv, norm, "rec.backbone.stem." + stem.Groups[1].Value);
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.downsample\.convolution\.weight$") is { Success: true } down)
        {
            return (conv, norm, $"rec.backbone.stages.{down.Groups[1].Value}.down");
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.blocks\.(\d+)\.layers\.(\d+)(\.conv[12])?\.convolution\.weight$") is { Success: true } layer)
        {
            return (conv, norm, $"rec.backbone.stages.{layer.Groups[1].Value}.{layer.Groups[2].Value}.layers.{layer.Groups[3].Value}{layer.Groups[4].Value}");
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.blocks\.(\d+)\.aggregation\.(\d+)\.convolution\.weight$") is { Success: true } agg)
        {
            return (conv, norm, $"rec.backbone.stages.{agg.Groups[1].Value}.{agg.Groups[2].Value}.agg.{agg.Groups[3].Value}");
        }

        return null;
    }
}
