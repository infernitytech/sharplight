using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face PP-LCNet image classifiers (<c>pp_lcnet</c>, PPLCNetForImageClassification: PaddlePaddle's <c>PP-LCNet_x{1_0,0_25}_textline_ori_safetensors</c>
/// and the other <c>*_safetensors</c> classifiers; #806) → canonical <c>pp_lcnet_cls</c> (documented on <see cref="PpLcNetClassifierAdapter"/>), weights under
/// <c>cls.</c>. Batch norms become per-channel scales and shifts after the convolutions (folded by the graph optimizer, #1552), Paddle's inference-time dropout scale (1 − <c>hidden_dropout_prob</c>) into the head's weight,
/// and the stem's input channels are reversed: transformers' processor normalizes RGB and hands the model BGR planes, the graph takes RGB.
/// </summary>
internal sealed class PpLcNetHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => PpLcNetClassifierAdapter.Architecture;

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["pp_lcnet"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if ((c.GetString("hidden_act") ?? "hardswish") != "hardswish")
        {
            yield return $"pp_lcnet: activation '{c.GetString("hidden_act")}' is not supported (hard-swish).";
        }

        if (c.GetInt("stem_stride") is { } stride && stride != 2)
        {
            yield return "pp_lcnet: only a stride-2 stem is supported.";
        }

        if (c.Get("id2label") is not { ValueKind: JsonValueKind.Object })
        {
            yield return "pp_lcnet: only the image classifier (with id2label) is supported, not the bare backbone.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var (processor, height, width) = Processor(c.Directory);
        var labels = c.Get("id2label")!.Value.EnumerateObject()
            .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: p.Value.GetString() ?? ""))
            .OrderBy(p => p.Index).Select(p => p.Label).ToArray();
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "backbone.layers"] = Layout(c),
            [a + "height"] = height,
            [a + "width"] = width,
            [PpLcNetClassifierAdapter.LabelsKey] = labels,
            [PpLcNetClassifierAdapter.ProcessorKey] = processor,
        };
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var weights = new PpOcrHfWeights(tensors, (float)(c.GetDouble("batch_norm_eps") ?? 1e-5));
        weights.ConvNorm("encoder.convolution.convolution", "encoder.convolution.normalization", "cls.backbone.stem", reverseInputChannels: true);
        foreach (var (name, _) in tensors)
        {
            if (weights.Consumed(name))
            {
                continue;
            }

            if (Regex.Match(name, @"^encoder\.blocks\.(\d+)\.layers\.(\d+)\.(depthwise|pointwise)_convolution\.convolution\.weight$") is { Success: true } conv)
            {
                string path = name[..^".convolution.weight".Length];
                string kind = conv.Groups[3].Value == "depthwise" ? "dw" : "pw";
                weights.ConvNorm(path + ".convolution", path + ".normalization", $"cls.backbone.blocks.{conv.Groups[1].Value}.{conv.Groups[2].Value}.{kind}");
            }
            else if (Regex.Match(name, @"^encoder\.blocks\.(\d+)\.layers\.(\d+)\.squeeze_excitation_module\.convolutions\.(\d+)\.(weight|bias)$") is { Success: true } se)
            {
                weights.Plain(name, $"cls.backbone.blocks.{se.Groups[1].Value}.{se.Groups[2].Value}.se.{(se.Groups[3].Value == "0" ? 0 : 1)}.{se.Groups[4].Value}");
            }
            else if (name == "last_convolution.weight")
            {
                weights.Plain(name, "cls.last_conv.weight");
            }
            else if (name == "head.weight")
            {
                weights.Scaled(name, "cls.head.weight", 1 - (float)(c.GetDouble("hidden_dropout_prob") ?? 0.2));
            }
            else if (name == "head.bias")
            {
                weights.Plain(name, "cls.head.bias");
            }
        }

        return weights.Finish(c.ModelType);
    }

    // transformers' PPLCNetConfig default blocks: per layer the depthwise stride (every layer of PP-LCNet is activated).
    private static readonly int[][] s_defaultStrides = [[1], [2, 1], [2, 1], [2, 1, 1, 1, 1, 1], [2, 1]];

    /// <summary>The backbone layout (<see cref="PpLcNetV3Backbone.Format"/>): each layer's depthwise stride, an integer or [height, width].</summary>
    internal static string Layout(HfConfig c)
    {
        var blocks = new List<List<PpLcNetV3Backbone.Layer>>();
        if (c.Get("block_configs") is { ValueKind: JsonValueKind.Array } configured)
        {
            foreach (var block in configured.EnumerateArray())
            {
                blocks.Add([.. block.EnumerateArray().Select(layer => layer[3].ValueKind == JsonValueKind.Array
                    ? new PpLcNetV3Backbone.Layer(layer[3][0].GetInt32(), layer[3][1].GetInt32(), true)
                    : new PpLcNetV3Backbone.Layer(layer[3].GetInt32(), layer[3].GetInt32(), true))]);
            }
        }
        else
        {
            blocks.AddRange(s_defaultStrides.Select(block => block.Select(s => new PpLcNetV3Backbone.Layer(s, s, true)).ToList()));
        }

        return PpLcNetV3Backbone.Format(blocks);
    }

    /// <summary>
    /// The image processor (PPLCNetImageProcessor) as JSON and the graph's input size: a resize of the short side to <c>resize_short</c> with a center crop of
    /// <c>crop_size</c> where the configuration asks for both (the defaults), otherwise a resize to exactly <c>size</c> (the orientation classifiers: 80 x 160).
    /// </summary>
    internal static (string Json, int Height, int Width) Processor(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        var p = File.Exists(path) ? JsonDocument.Parse(File.ReadAllText(path)).RootElement : default;
        bool Has(string key, out JsonElement value)
        {
            value = default;
            return p.ValueKind == JsonValueKind.Object && p.TryGetProperty(key, out value) && value.ValueKind != JsonValueKind.Null;
        }

        float[] Values(string key, float[] fallback) => Has(key, out var v) && v.ValueKind == JsonValueKind.Array ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())] : fallback;
        int Side(string key, string side, int fallback) => Has(key, out var v)
            ? v.ValueKind == JsonValueKind.Number ? v.GetInt32() : v.TryGetProperty(side, out var s) ? s.GetInt32() : fallback
            : fallback;
        var json = new JsonObject
        {
            ["filter"] = "bilinear",
            ["rescale"] = Has("rescale_factor", out var r) ? (float)r.GetDouble() : 1f / 255f,
            ["mean"] = new JsonArray([.. Values("image_mean", [0.406f, 0.456f, 0.485f]).Select(v => (JsonNode?)JsonValue.Create(v))]),
            ["std"] = new JsonArray([.. Values("image_std", [0.225f, 0.224f, 0.229f]).Select(v => (JsonNode?)JsonValue.Create(v))]),
        };
        bool crop = !Has("do_center_crop", out var doCrop) || doCrop.ValueKind == JsonValueKind.True;
        JsonElement shortSide = default;
        bool resizeShort = p.ValueKind != JsonValueKind.Object || !p.TryGetProperty("resize_short", out shortSide) || shortSide.ValueKind != JsonValueKind.Null;
        int height;
        int width;
        if (crop && resizeShort)
        {
            height = Side("crop_size", "height", 224);
            width = Side("crop_size", "width", 224);
            json["resizeMode"] = "shortest-edge";
            json["shortestEdge"] = shortSide.ValueKind == JsonValueKind.Number ? shortSide.GetInt32() : 256;
            json["cropWidth"] = width;
            json["cropHeight"] = height;
        }
        else if (!crop && !resizeShort)
        {
            height = Side("size", "height", 256);
            width = Side("size", "width", 256);
            json["resizeMode"] = "exact";
            json["width"] = width;
            json["height"] = height;
        }
        else
        {
            throw new NotSupportedException($"pp_lcnet: preprocessor_config.json in {directory} combines resize_short and do_center_crop in a way that is not supported.");
        }

        return (json.ToJsonString(), height, width);
    }
}
