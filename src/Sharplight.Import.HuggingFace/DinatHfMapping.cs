using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face DiNAT image classifiers (<c>dinat</c>: DinatForImageClassification, e.g. <c>shi-labs/dinat-mini-in1k-224</c>, #971) → canonical <c>dinat</c>
/// (documented on <c>DinatClassifierAdapter</c>). The backbone's names (<see cref="BackboneName"/>) are shared with Mask2Former and OneFormer on DiNAT.
/// Not supported: layer scale (<c>layer_scale_init_value</c> &gt; 0), patch sizes other than 4 (transformers rejects them too), activations other than GELU.
/// </summary>
internal sealed partial class DinatHfMapping : IHfArchitectureMapping
{
    /// <inheritdoc/>
    public string Architecture => "dinat";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["dinat"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c) => ValidateBackbone(c.Root, "dinat");

    /// <summary>The problems of a DiNAT configuration (a whole <c>dinat</c> config or a <c>backbone_config</c>) for <paramref name="owner"/>'s messages.</summary>
    internal static IEnumerable<string> ValidateBackbone(JsonElement config, string owner)
    {
        if (config.TryGetProperty("layer_scale_init_value", out var scale) && scale.ValueKind == JsonValueKind.Number && scale.GetDouble() > 0)
        {
            yield return $"{owner}: DiNAT layer scale (layer_scale_init_value > 0) is not supported.";
        }

        if (config.TryGetProperty("patch_size", out var patch) && patch.ValueKind == JsonValueKind.Number && patch.GetInt32() != 4)
        {
            yield return $"{owner}: DiNAT patch size {patch.GetInt32()} is not supported (4 only).";
        }

        if (config.TryGetProperty("hidden_act", out var act) && act.GetString() != "gelu")
        {
            yield return $"{owner}: DiNAT activation '{act.GetString()}' is not supported (gelu only).";
        }

        if (config.TryGetProperty("qkv_bias", out var bias) && bias.ValueKind == JsonValueKind.False)
        {
            yield return $"{owner}: DiNAT without query / key / value biases is not supported.";
        }
    }

    /// <summary>
    /// The backbone hyper-parameters of a DiNAT configuration under <paramref name="prefix"/>: <c>embed_dim</c>, <c>depths</c>, <c>head_counts</c>,
    /// <c>kernel_size</c>, <c>dilations</c> (stages separated by <c>;</c>) and <c>{epsKey}</c>.
    /// </summary>
    internal static void BackboneHyperParameters(JsonElement config, string prefix, string epsKey, Dictionary<string, object> md)
    {
        int[] Ints(string key) => [.. config.GetProperty(key).EnumerateArray().Select(v => v.GetInt32())];
        int[] depths = config.TryGetProperty("depths", out _) ? Ints("depths") : [3, 4, 6, 5];
        md[prefix + "embed_dim"] = config.TryGetProperty("embed_dim", out var embed) ? embed.GetInt32() : 64;
        md[prefix + "depths"] = string.Join(',', depths);
        md[prefix + "head_counts"] = string.Join(',', config.TryGetProperty("num_heads", out _) ? Ints("num_heads") : [2, 4, 8, 16]);
        md[prefix + "kernel_size"] = config.TryGetProperty("kernel_size", out var kernel) ? kernel.GetInt32() : 7;
        int[][] dilations = config.TryGetProperty("dilations", out var d) && d.ValueKind == JsonValueKind.Array
            ? [.. d.EnumerateArray().Select(s => s.EnumerateArray().Select(v => v.GetInt32()).ToArray())]
            : [.. depths.Select(n => Enumerable.Repeat(1, n).ToArray())];
        md[prefix + "dilations"] = string.Join(';', dilations.Select(s => string.Join(',', s)));
        md[prefix + epsKey] = config.TryGetProperty("layer_norm_eps", out var eps) ? eps.GetSingle() : 1e-5f;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        var processor = HfImageProcessorConfig.Read(c.Directory, 224);
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "image_size"] = HfImageProcessorConfig.InputSize(processor, 224),
            [CanonicalKeys.ImageProcessor] = processor.ToJson().ToJsonString(),
        };
        BackboneHyperParameters(c.Root, a, "layer_norm_eps", md);
        if (c.Get("id2label") is { ValueKind: JsonValueKind.Object } map)
        {
            md[CanonicalKeys.ClassifierLabels] = map.EnumerateObject()
                .Select(p => (Index: int.Parse(p.Name, CultureInfo.InvariantCulture), Label: p.Value.GetString() ?? ""))
                .OrderBy(p => p.Index).Select(p => p.Label).ToArray();
        }

        return md;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        foreach (var (rawName, tensor) in tensors)
        {
            string? canonical = rawName switch
            {
                "classifier.weight" or "classifier.bias" => rawName,
                "dinat.layernorm.weight" or "dinat.layernorm.bias" => "head.norm." + rawName[(rawName.LastIndexOf('.') + 1)..],
                _ when rawName.StartsWith("dinat.", StringComparison.Ordinal) && BackboneName(rawName["dinat.".Length..]) is { } name => "backbone." + name,
                _ => null,
            };
            if (canonical is null)
            {
                collector.AddUnmapped(rawName);
                continue;
            }

            var info = tensor.ToWeightInfo();
            collector.Add(WeightValues.ToF32(info, canonical));
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }

    /// <summary>
    /// The canonical <c>DinatBackbone</c> name of a transformers DiNAT weight without its model prefix (<c>embeddings.*</c>, <c>encoder.levels.*</c> and the
    /// backbone's <c>hidden_states_norms.stage{n}.*</c>), or <see langword="null"/>.
    /// </summary>
    internal static string? BackboneName(string n)
    {
        if (PatchName().Match(n) is { Success: true } patch)
        {
            return $"patch_embed.{patch.Groups[1].Value}.{patch.Groups[2].Value}";
        }

        if (n is "embeddings.norm.weight" or "embeddings.norm.bias")
        {
            return "patch_norm." + n[(n.LastIndexOf('.') + 1)..];
        }

        if (StageNormName().Match(n) is { Success: true } norm)
        {
            return $"norms.{int.Parse(norm.Groups[1].Value, CultureInfo.InvariantCulture) - 1}.{norm.Groups[2].Value}";
        }

        if (DownName().Match(n) is { Success: true } down)
        {
            return down.Groups[2].Value == "reduction"
                ? $"layers.{down.Groups[1].Value}.down.conv.{down.Groups[3].Value}"
                : $"layers.{down.Groups[1].Value}.down.norm.{down.Groups[3].Value}";
        }

        if (LayerName().Match(n) is not { Success: true } layer)
        {
            return null;
        }

        string module = layer.Groups[3].Value switch
        {
            "layernorm_before" => "norm1",
            "attention.self.query" => "attn.q",
            "attention.self.key" => "attn.k",
            "attention.self.value" => "attn.v",
            "attention.output.dense" => "attn.o",
            "layernorm_after" => "norm2",
            "intermediate.dense" => "mlp.up",
            "output.dense" => "mlp.down",
            _ => "",
        };
        string p = $"layers.{layer.Groups[1].Value}.blocks.{layer.Groups[2].Value}.";
        if (layer.Groups[3].Value == "attention.self" && layer.Groups[4].Value == "rpb")
        {
            return p + "attn.rpb";
        }

        return module.Length == 0 || layer.Groups[4].Value is not ("weight" or "bias") ? null : $"{p}{module}.{layer.Groups[4].Value}";
    }

    [GeneratedRegex(@"^embeddings\.patch_embeddings\.projection\.(0|1)\.(weight|bias)$")]
    private static partial Regex PatchName();

    [GeneratedRegex(@"^hidden_states_norms\.stage(\d+)\.(weight|bias)$")]
    private static partial Regex StageNormName();

    [GeneratedRegex(@"^encoder\.levels\.(\d+)\.downsample\.(reduction|norm)\.(weight|bias)$")]
    private static partial Regex DownName();

    [GeneratedRegex(@"^encoder\.levels\.(\d+)\.layers\.(\d+)\.(.+)\.(weight|bias|rpb)$")]
    private static partial Regex LayerName();
}
