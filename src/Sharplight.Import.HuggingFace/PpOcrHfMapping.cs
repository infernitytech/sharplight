using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;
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

    /// <summary>The recognizer beside the detector: the folder whose name has <c>_rec</c> where the detector's has <c>_det</c>.</summary>
    /// <param name="directory">The detector's folder.</param>
    public IReadOnlyDictionary<string, string> FindCompanions(string directory)
        => PpOcrHfWeights.Sibling(directory) is { } recognizer
            ? new Dictionary<string, string> { [AuxiliaryRoles.TextRecognizer] = recognizer }
            : new Dictionary<string, string>();
}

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

/// <summary>
/// Weight mapping shared by the PP-OCR detector and recognizer: plain renames, batch norms folded into (transposed) convolutions and PP-LCNetV3's
/// re-parameterizable layers folded into one convolution each. Every source tensor must be consumed (<see cref="Finish"/>).
/// </summary>
internal sealed class PpOcrHfWeights(IReadOnlyDictionary<string, SafetensorsTensor> tensors, float eps)
{
    /// <summary>The default PP-LCNetV3 blocks (transformers' <c>PPLCNetV3Config</c>): kernel, input / output channels before scaling, stride, squeeze-and-excitation.</summary>
    private static readonly object[][][] s_defaultBlocks =
    [
        [[3, 16, 32, 1, false]],
        [[3, 32, 64, 2, false], [3, 64, 64, 1, false]],
        [[3, 64, 128, 2, false], [3, 128, 128, 1, false]],
        [[3, 128, 256, 2, false], [5, 256, 256, 1, false], [5, 256, 256, 1, false], [5, 256, 256, 1, false], [5, 256, 256, 1, false]],
        [[5, 256, 512, 2, true], [5, 512, 512, 1, true], [5, 512, 512, 1, false], [5, 512, 512, 1, false]],
    ];

    private readonly HashSet<string> _consumed = new(StringComparer.Ordinal);
    private readonly HfWeightCollector _collector = new();

    /// <summary>Whether a source tensor has been mapped (as part of a fold).</summary>
    public bool Consumed(string name) => _consumed.Contains(name) || name.EndsWith("num_batches_tracked", StringComparison.Ordinal);

    /// <summary>A tensor under a new name, as F32 for vectors.</summary>
    public void Plain(string name, string canonical)
    {
        var info = tensors[name].ToWeightInfo();
        _collector.Add(info.Shape.Rank == 1 ? HfTransforms.Plain(info, canonical) : info.As(canonical));
        _consumed.Add(name);
    }

    /// <summary>A convolution (<c>{conv}.weight</c>, optional <c>{conv}.bias</c>) with its batch norm folded in, as <c>{canonical}.weight</c> / <c>.bias</c>.</summary>
    public void FoldConv(string conv, string norm, string canonical, bool reverseInputChannels = false)
    {
        var shape = tensors[conv + ".weight"].ToWeightInfo().Shape;
        Use(conv + ".weight", conv + ".bias");
        UseNorm(norm);
        Add(canonical, shape, shape[0].Fixed, () =>
        {
            var w = Decode(conv + ".weight");
            var (scale, shift) = Norm(norm);
            var b = TryDecode(conv + ".bias");
            int outputs = (int)shape[0].Fixed;
            int inputs = (int)shape[1].Fixed;
            int kernel = w.Length / outputs / inputs;
            var weight = new float[w.Length];
            for (int o = 0; o < outputs; o++)
            {
                for (int i = 0; i < inputs; i++)
                {
                    int from = reverseInputChannels ? inputs - 1 - i : i;
                    for (int k = 0; k < kernel; k++)
                    {
                        weight[((o * inputs) + i) * kernel + k] = w[((o * inputs) + from) * kernel + k] * scale[o];
                    }
                }
            }

            return (weight, [.. shift.Select((s, o) => s + (b is null ? 0 : b[o] * scale[o]))]);
        });
    }

    /// <summary>A transposed convolution (weight [in, out, kh, kw] and bias) with its batch norm folded in per output channel.</summary>
    public void FoldTransposed(string conv, string norm, string canonical)
    {
        var shape = tensors[conv + ".weight"].ToWeightInfo().Shape;
        Use(conv + ".weight", conv + ".bias");
        UseNorm(norm);
        Add(canonical, shape, shape[1].Fixed, () =>
        {
            var w = Decode(conv + ".weight");
            var (scale, shift) = Norm(norm);
            var b = TryDecode(conv + ".bias");
            int inputs = (int)shape[0].Fixed;
            int outputs = (int)shape[1].Fixed;
            int kernel = w.Length / outputs / inputs;
            var weight = new float[w.Length];
            for (int i = 0; i < inputs; i++)
            {
                for (int o = 0; o < outputs; o++)
                {
                    for (int k = 0; k < kernel; k++)
                    {
                        int at = ((i * outputs) + o) * kernel + k;
                        weight[at] = w[at] * scale[o];
                    }
                }
            }

            return (weight, [.. shift.Select((s, o) => s + (b is null ? 0 : b[o] * scale[o]))]);
        });
    }

    /// <summary>
    /// A PP-LCNetV3 backbone under <paramref name="source"/> (<c>convolution</c> stem, <c>blocks.{s}.layers.{l}</c>) as <see cref="PpLcNetV3Backbone"/> reads it;
    /// nothing when the checkpoint has no such stem.
    /// </summary>
    public void LcNet(string source, string target, bool reverseStemChannels)
    {
        if (!tensors.ContainsKey(source + "convolution.convolution.weight"))
        {
            return;
        }

        FoldConv(source + "convolution.convolution", source + "convolution.normalization", target + "stem", reverseStemChannels);
        foreach (var name in tensors.Keys.ToList())
        {
            if (Regex.Match(name, "^" + Regex.Escape(source) + @"blocks\.(\d+)\.layers\.(\d+)\.(depthwise|pointwise)_convolution\.lab\.scale$") is { Success: true } rep)
            {
                string layer = $"{target}blocks.{rep.Groups[1].Value}.{rep.Groups[2].Value}.";
                FoldRep(name[..^".lab.scale".Length], layer + (rep.Groups[3].Value == "depthwise" ? "dw" : "pw"));
            }
            else if (Regex.Match(name, "^" + Regex.Escape(source) + @"blocks\.(\d+)\.layers\.(\d+)\.squeeze_excitation_module\.convolutions\.(\d+)\.(weight|bias)$") is { Success: true } se)
            {
                Plain(name, $"{target}blocks.{se.Groups[1].Value}.{se.Groups[2].Value}.se.{(se.Groups[3].Value == "0" ? 0 : 1)}.{se.Groups[4].Value}");
            }
        }
    }

    // A learnable rep layer: (Σ k x k branches + the 1 x 1 branch centred + the identity's norm on the diagonal) · lab.scale + lab.bias, each branch's norm
    // folded; the activation's affine block as act_scale / act_bias.
    private void FoldRep(string layer, string canonical)
    {
        var branches = tensors.Keys.Where(n => Regex.IsMatch(n, "^" + Regex.Escape(layer) + @"\.conv_symmetric\.\d+\.convolution\.weight$")).Order(StringComparer.Ordinal).ToList();
        var shape = tensors[branches[0]].ToWeightInfo().Shape;
        bool small = tensors.ContainsKey(layer + ".conv_small_symmetric.convolution.weight");
        bool identity = tensors.ContainsKey(layer + ".identity.weight");
        foreach (var branch in branches)
        {
            Use(branch);
            UseNorm(branch[..^".convolution.weight".Length] + ".normalization");
        }

        if (small)
        {
            Use(layer + ".conv_small_symmetric.convolution.weight");
            UseNorm(layer + ".conv_small_symmetric.normalization");
        }

        if (identity)
        {
            UseNorm(layer + ".identity");
        }

        Use(layer + ".lab.scale", layer + ".lab.bias");
        Add(canonical, shape, shape[0].Fixed, () =>
        {
            int outputs = (int)shape[0].Fixed;
            int perGroup = (int)shape[1].Fixed;
            int kh = (int)shape[2].Fixed;
            int kw = (int)shape[3].Fixed;
            var weight = new float[outputs * perGroup * kh * kw];
            var bias = new float[outputs];
            void AddBranch(string conv, string norm, int bh, int bw)
            {
                var w = Decode(conv + ".weight");
                var (scale, shift) = Norm(norm);
                int dy = (kh - bh) / 2;
                int dx = (kw - bw) / 2;
                for (int o = 0; o < outputs; o++)
                {
                    bias[o] += shift[o];
                    for (int i = 0; i < perGroup; i++)
                    {
                        for (int y = 0; y < bh; y++)
                        {
                            for (int x = 0; x < bw; x++)
                            {
                                weight[(((o * perGroup) + i) * kh + y + dy) * kw + x + dx] += w[(((o * perGroup) + i) * bh + y) * bw + x] * scale[o];
                            }
                        }
                    }
                }
            }

            foreach (var branch in branches)
            {
                string conv = branch[..^".weight".Length];
                AddBranch(conv, conv[..^".convolution".Length] + ".normalization", kh, kw);
            }

            if (small)
            {
                AddBranch(layer + ".conv_small_symmetric.convolution", layer + ".conv_small_symmetric.normalization", 1, 1);
            }

            if (identity)
            {
                var (scale, shift) = Norm(layer + ".identity");
                for (int o = 0; o < outputs; o++)
                {
                    bias[o] += shift[o];
                    weight[(((o * perGroup) + (o % perGroup)) * kh + (kh / 2)) * kw + (kw / 2)] += scale[o];
                }
            }

            float labScale = Decode(layer + ".lab.scale")[0];
            float labBias = Decode(layer + ".lab.bias")[0];
            return ([.. weight.Select(v => v * labScale)], [.. bias.Select(v => (v * labScale) + labBias)]);
        });
        if (tensors.ContainsKey(layer + ".act.lab.scale"))
        {
            Plain(layer + ".act.lab.scale", canonical + ".act_scale");
            Plain(layer + ".act.lab.bias", canonical + ".act_bias");
        }
    }

    /// <summary>The mapped weights; throws when a source tensor was not mapped.</summary>
    public IReadOnlyDictionary<string, WeightInfo> Finish(string? modelType)
    {
        foreach (var name in tensors.Keys.Where(n => !Consumed(n)))
        {
            _collector.AddUnmapped(name);
        }

        _collector.ThrowIfUnmapped(modelType);
        return _collector.Weights;
    }

    // The folded weight and bias, computed once when either is first read.
    private void Add(string canonical, Shape shape, long outputs, Func<(float[] Weight, float[] Bias)> fold)
    {
        var folded = new Lazy<(float[] Weight, float[] Bias)>(fold);
        _collector.Add(WeightInfo.Derived(canonical + ".weight", DataType.F32, shape, () => HfTransforms.EncodeF32(folded.Value.Weight)));
        _collector.Add(WeightInfo.Derived(canonical + ".bias", DataType.F32, new Shape(outputs), () => HfTransforms.EncodeF32(folded.Value.Bias)));
    }

    private void Use(params string[] names) => _consumed.UnionWith(names);

    private void UseNorm(string norm) => Use(norm + ".weight", norm + ".bias", norm + ".running_mean", norm + ".running_var");

    // A batch norm as scale γ / √(σ² + ε) and shift β − μ · scale.
    private (float[] Scale, float[] Shift) Norm(string norm)
    {
        var gamma = Decode(norm + ".weight");
        var beta = Decode(norm + ".bias");
        var mean = Decode(norm + ".running_mean");
        var variance = Decode(norm + ".running_var");
        var scale = gamma.Select((g, i) => g / MathF.Sqrt(variance[i] + eps)).ToArray();
        return (scale, [.. beta.Select((b, i) => b - (mean[i] * scale[i]))]);
    }

    private float[] Decode(string name) => HfTransforms.DecodeF32(tensors[name].ToWeightInfo());

    private float[]? TryDecode(string name) => tensors.ContainsKey(name) ? Decode(name) : null;

    /// <summary>The backbone configuration of a PP-OCR checkpoint.</summary>
    public static JsonElement? Backbone(HfConfig c) => c.Root.TryGetProperty("backbone_config", out var backbone) && backbone.ValueKind == JsonValueKind.Object ? backbone : null;

    /// <summary>The PP-LCNetV3 layout (<see cref="PpLcNetV3Backbone.Format"/>) of a backbone configuration, transformers' default blocks when it lists none.</summary>
    public static string LcNetLayout(JsonElement backbone)
    {
        var blocks = new List<List<PpLcNetV3Backbone.Layer>>();
        if (backbone.TryGetProperty("block_configs", out var configured) && configured.ValueKind == JsonValueKind.Array)
        {
            foreach (var block in configured.EnumerateArray())
            {
                blocks.Add([.. block.EnumerateArray().Select(layer => Layer(layer[3]))]);
            }
        }
        else
        {
            blocks.AddRange(s_defaultBlocks.Select(block => block.Select(layer => new PpLcNetV3Backbone.Layer((int)layer[3], (int)layer[3], (int)layer[3] != 2)).ToList()));
        }

        return PpLcNetV3Backbone.Format(blocks);
    }

    // A layer's stride: an integer (stride 2 skips the depthwise activation in transformers' PPLCNetV3LearnableRepLayer) or [height, width].
    private static PpLcNetV3Backbone.Layer Layer(JsonElement stride)
        => stride.ValueKind == JsonValueKind.Array
            ? new PpLcNetV3Backbone.Layer(stride[0].GetInt32(), stride[1].GetInt32(), true)
            : new PpLcNetV3Backbone.Layer(stride.GetInt32(), stride.GetInt32(), stride.GetInt32() != 2);

    /// <summary>A stride list of the HGNetV2 configuration as <c>HxW</c> items.</summary>
    public static string Strides(JsonElement backbone, string property, string fallback)
    {
        if (!backbone.TryGetProperty(property, out var strides) || strides.ValueKind != JsonValueKind.Array)
        {
            return string.Join(',', fallback.Split(',').Select(s => $"{s}x{s}"));
        }

        return string.Join(',', strides.EnumerateArray().Select(s => s.ValueKind == JsonValueKind.Array
            ? string.Create(CultureInfo.InvariantCulture, $"{s[0].GetInt32()}x{s[1].GetInt32()}")
            : string.Create(CultureInfo.InvariantCulture, $"{s.GetInt32()}x{s.GetInt32()}")));
    }

    private static JsonElement? Preprocessor(string directory)
    {
        string path = Path.Combine(directory, "preprocessor_config.json");
        return File.Exists(path) ? JsonDocument.Parse(File.ReadAllText(path)).RootElement : null;
    }

    /// <summary>An integer of <c>preprocessor_config.json</c>.</summary>
    public static int? ProcessorInt(string directory, string key)
        => Preprocessor(directory) is { } p && p.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : null;

    /// <summary>A size entry (<c>size.height</c>) of <c>preprocessor_config.json</c>.</summary>
    public static int? ProcessorSize(string directory, string key, string side)
        => Preprocessor(directory) is { } p && p.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Object && v.TryGetProperty(side, out var s) ? s.GetInt32() : null;

    /// <summary>The recognizer's character list (CTC class 0 is <c>blank</c>).</summary>
    public static string[]? Characters(string directory)
        => Preprocessor(directory) is { } p && p.TryGetProperty("character_list", out var list) && list.ValueKind == JsonValueKind.Array
            ? [.. list.EnumerateArray().Select(c => c.GetString() ?? "")]
            : null;

    /// <summary>
    /// The image processor (bilinear resize, rescale, normalization in RGB order) as JSON; the client sets the size per image. The mean and standard
    /// deviation come from <c>preprocessor_config.json</c> when it lists them.
    /// </summary>
    public static string Processor(string directory, float[] mean, float[] std)
    {
        var p = Preprocessor(directory);
        float[] Values(string key, float[] fallback) => p is { } config && config.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())]
            : fallback;
        float rescale = p is { } c && c.TryGetProperty("rescale_factor", out var r) ? (float)r.GetDouble() : 1f / 255f;
        var json = new JsonObject
        {
            ["resizeMode"] = "exact",
            ["filter"] = "bilinear",
            ["rescale"] = rescale,
            ["mean"] = new JsonArray([.. Values("image_mean", mean).Select(v => (JsonNode?)JsonValue.Create(v))]),
            ["std"] = new JsonArray([.. Values("image_std", std).Select(v => (JsonNode?)JsonValue.Create(v))]),
        };
        return json.ToJsonString();
    }

    /// <summary>
    /// The recognizer folder beside a detector folder: the deepest path segment with <c>_det</c> gets <c>_rec</c>; in a Hugging Face cache
    /// (<c>models--org--name_det/snapshots/hash</c>) any snapshot of the recognizer's repository.
    /// </summary>
    public static string? Sibling(string directory)
    {
        var full = Path.GetFullPath(directory).TrimEnd(Path.DirectorySeparatorChar);
        var parts = full.Split(Path.DirectorySeparatorChar);
        for (int i = parts.Length - 1; i >= 0; i--)
        {
            int at = parts[i].LastIndexOf("_det", StringComparison.OrdinalIgnoreCase);
            if (at < 0)
            {
                continue;
            }

            var copy = (string[])parts.Clone();
            copy[i] = string.Concat(parts[i].AsSpan(0, at), "_rec", parts[i].AsSpan(at + 4));
            string candidate = string.Join(Path.DirectorySeparatorChar, copy);
            if (File.Exists(Path.Combine(candidate, "config.json")))
            {
                return candidate;
            }

            if (i + 2 < parts.Length && parts[i + 1] == "snapshots")
            {
                string snapshots = string.Join(Path.DirectorySeparatorChar, copy[..(i + 2)]);
                return Directory.Exists(snapshots)
                    ? Directory.EnumerateDirectories(snapshots).Order(StringComparer.Ordinal).FirstOrDefault(d => File.Exists(Path.Combine(d, "config.json")))
                    : null;
            }

            return null;
        }

        return null;
    }
}
