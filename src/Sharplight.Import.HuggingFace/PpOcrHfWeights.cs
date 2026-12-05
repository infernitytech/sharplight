using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Architectures;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Weight mapping shared by the PP-OCR detector and recognizer: plain renames, (transposed) convolutions with their batch norms as per-channel
/// scales and shifts the graph optimizer folds (#1552), and PP-LCNetV3's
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
        _collector.Add(info.Shape.Rank == 1 ? WeightTransforms.Plain(info, canonical) : info.As(canonical));
        _consumed.Add(name);
    }

    /// <summary>A tensor under a new name, as F32, multiplied by <paramref name="factor"/>.</summary>
    public void Scaled(string name, string canonical, float factor)
    {
        var shape = tensors[name].ToWeightInfo().Shape;
        Use(name);
        _collector.Add(WeightInfo.Derived(canonical, DataType.F32, shape, () => WeightValues.ToBytes([.. Decode(name).Select(v => v * factor)])));
    }

    /// <summary>
    /// A convolution (<c>{conv}.weight</c>, optional <c>{conv}.bias</c>) with its batch norm, as <c>{canonical}.weight</c> / <c>.bias</c> and the
    /// normalization <c>{canonical}.norm.scale</c> / <c>.shift</c> (<see cref="HfConvBatchNorm"/>; the graph optimizer folds it, #1552).
    /// </summary>
    /// <remarks>A 1-D convolution's weight [out, in, k] is stored as a 2-D one, [out, in, 1, k], when <paramref name="asConv2d"/> is set.</remarks>
    public void ConvNorm(string conv, string norm, string canonical, bool reverseInputChannels = false, bool asConv2d = false)
    {
        var info = tensors[conv + ".weight"].ToWeightInfo();
        var shape = info.Shape;
        if (asConv2d && shape.Rank == 3)
        {
            shape = new Shape(shape[0].Fixed, shape[1].Fixed, 1, shape[2].Fixed);
        }

        Use(conv + ".weight", conv + ".bias");
        UseNorm(norm);
        var weight = reverseInputChannels ? WeightInfo.Derived(info.Name, DataType.F32, shape, () => WeightValues.ToBytes(ReverseInputChannels(Decode(conv + ".weight"), shape))) : info.As(info.Name, shape);
        HfConvBatchNorm.Add(_collector, canonical, weight, tensors.TryGetValue(conv + ".bias", out var bias) ? bias.ToWeightInfo() : null,
            parameter => tensors[norm + "." + parameter].ToWeightInfo(), eps);
    }

    /// <summary>
    /// A transposed convolution (weight [in, out, kh, kw], optional bias) with its batch norm per output channel, as <c>{canonical}.weight</c> /
    /// <c>.bias</c> and <c>{canonical}.norm.scale</c> / <c>.shift</c> [out, 1, 1] (folded by the graph optimizer, #1552).
    /// </summary>
    public void TransposedNorm(string conv, string norm, string canonical)
    {
        var info = tensors[conv + ".weight"].ToWeightInfo();
        Use(conv + ".weight", conv + ".bias");
        UseNorm(norm);
        _collector.Add(WeightValues.ToF32(info, canonical + ".weight"));
        if (tensors.TryGetValue(conv + ".bias", out var bias))
        {
            _collector.Add(WeightValues.ToF32(bias.ToWeightInfo(), canonical + ".bias"));
        }

        WeightInfo T(string parameter) => tensors[norm + "." + parameter].ToWeightInfo();
        var (scale, shift) = BatchNormValues.Weights(T("weight"), T("bias"), T("running_mean"), T("running_var"), eps, canonical + ConvNormalization.Suffix,
            new Shape(info.Shape[1].Fixed, 1, 1));
        _collector.Add(scale);
        _collector.Add(shift);
    }

    // A convolution weight [out, in, ...] with its input channels in reverse order (BGR models fed RGB images).
    private static float[] ReverseInputChannels(float[] w, Shape shape)
    {
        int outputs = (int)shape[0].Fixed;
        int inputs = (int)shape[1].Fixed;
        int kernel = w.Length / outputs / inputs;
        var weight = new float[w.Length];
        for (int o = 0; o < outputs; o++)
        {
            for (int i = 0; i < inputs; i++)
            {
                Array.Copy(w, ((o * inputs) + inputs - 1 - i) * kernel, weight, ((o * inputs) + i) * kernel, kernel);
            }
        }

        return weight;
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

        ConvNorm(source + "convolution.convolution", source + "convolution.normalization", target + "stem", reverseStemChannels);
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

    /// <summary>
    /// A PP-LCNetV4 backbone under <paramref name="source"/> (<c>convolution.{stem1..stem4 | conv1, conv2}</c> stem, <c>blocks.{s}.blocks.{l}</c>) as
    /// <see cref="PpLcNetV4Backbone"/> reads it, the first stem convolution's input channels reversed when <paramref name="reverseStemChannels"/>; nothing when the
    /// checkpoint has no such blocks.
    /// </summary>
    public void LcNetV4(string source, string target, bool reverseStemChannels)
    {
        foreach (var name in tensors.Keys.ToList())
        {
            if (Regex.Match(name, "^" + Regex.Escape(source) + @"convolution\.(stem\w+|conv\d)\.convolution\.weight$") is { Success: true } stem)
            {
                string part = stem.Groups[1].Value;
                string conv = name[..^".weight".Length];
                ConvNorm(conv, conv[..^".convolution".Length] + ".normalization", target + "stem." + part, reverseStemChannels && part is "stem1" or "conv1");
            }
            else if (Regex.Match(name, "^" + Regex.Escape(source) + @"blocks\.(\d+)\.blocks\.(\d+)\.(.+)$") is { Success: true } layer)
            {
                string canonical = $"{target}blocks.{layer.Groups[1].Value}.{layer.Groups[2].Value}.";
                string path = name[..^layer.Groups[3].Value.Length];
                switch (layer.Groups[3].Value)
                {
                    case "token_conv.weight":
                        // Same channels at stride 1: a plain depthwise convolution with a bias, no batch norm.
                        Plain(name, canonical + "dw.weight");
                        Plain(path + "token_conv.bias", canonical + "dw.bias");
                        break;
                    case "token_conv.convolution.weight":
                        ConvNorm(path + "token_conv.convolution", path + "token_conv.normalization", canonical + "dw");
                        break;
                    case "channel_conv1.convolution.weight":
                        ConvNorm(path + "channel_conv1.convolution", path + "channel_conv1.normalization", canonical + "pw1");
                        break;
                    case "channel_conv2.convolution.weight":
                        ConvNorm(path + "channel_conv2.convolution", path + "channel_conv2.normalization", canonical + "pw2");
                        break;
                    case var se when Regex.Match(se, @"^token_squeeze_excitation\.convolutions\.(\d+)\.(weight|bias)$") is { Success: true } m:
                        Plain(name, $"{canonical}se.{(m.Groups[1].Value == "0" ? 0 : 1)}.{m.Groups[2].Value}");
                        break;
                }
            }
        }
    }

    /// <summary>
    /// A transformers HGNetV2 backbone under <c>model.backbone.</c> (<c>embedder.stem*</c>, <c>encoder.stages.{s}</c>) as <see cref="HgNetV2Backbone"/> reads it,
    /// every convolution with its batch norm; the first stem convolution's input channels reversed when <paramref name="reverseStemChannels"/>.
    /// </summary>
    public void HgNet(string target, bool reverseStemChannels)
    {
        foreach (var name in tensors.Keys.ToList())
        {
            if (!name.EndsWith(".convolution.weight", StringComparison.Ordinal) || HgNetCanonical(name) is not { } canonical)
            {
                continue;
            }

            string conv = name[..^".weight".Length];
            ConvNorm(conv, conv[..^".convolution".Length] + ".normalization", target + canonical, reverseStemChannels && canonical == "stem.stem1");
        }
    }

    // The canonical name (below the backbone prefix) of an HGNetV2 convolution weight of transformers' backbone.
    private static string? HgNetCanonical(string name)
    {
        if (Regex.Match(name, @"^model\.backbone\.embedder\.(stem\w+)\.convolution\.weight$") is { Success: true } stem)
        {
            return "stem." + stem.Groups[1].Value;
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.downsample\.convolution\.weight$") is { Success: true } down)
        {
            return $"stages.{down.Groups[1].Value}.down";
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.blocks\.(\d+)\.layers\.(\d+)(\.conv[12])?\.convolution\.weight$") is { Success: true } layer)
        {
            return $"stages.{layer.Groups[1].Value}.{layer.Groups[2].Value}.layers.{layer.Groups[3].Value}{layer.Groups[4].Value}";
        }

        if (Regex.Match(name, @"^model\.backbone\.encoder\.stages\.(\d+)\.blocks\.(\d+)\.aggregation\.(\d+)\.convolution\.weight$") is { Success: true } agg)
        {
            return $"stages.{agg.Groups[1].Value}.{agg.Groups[2].Value}.agg.{agg.Groups[3].Value}";
        }

        return null;
    }

    /// <summary>
    /// Several same-sized convolutions over one input whose outputs are summed (stride 1, centred padding), as one convolution of the largest kernel:
    /// each kernel added at the centre, the biases summed.
    /// </summary>
    public void SumConvs(IReadOnlyList<string> convs, string canonical)
    {
        var shapes = convs.Select(c => tensors[c + ".weight"].ToWeightInfo().Shape).ToList();
        long kh = shapes.Max(s => s[2].Fixed);
        long kw = shapes.Max(s => s[3].Fixed);
        var shape = new Shape(shapes[0][0].Fixed, shapes[0][1].Fixed, kh, kw);
        foreach (var conv in convs)
        {
            Use(conv + ".weight", conv + ".bias");
        }

        Add(canonical, shape, shape[0].Fixed, () =>
        {
            int outputs = (int)shape[0].Fixed;
            int inputs = (int)shape[1].Fixed;
            var weight = new float[outputs * inputs * kh * kw];
            var bias = new float[outputs];
            for (int c = 0; c < convs.Count; c++)
            {
                var w = Decode(convs[c] + ".weight");
                int bh = (int)shapes[c][2].Fixed;
                int bw = (int)shapes[c][3].Fixed;
                int dy = ((int)kh - bh) / 2;
                int dx = ((int)kw - bw) / 2;
                for (int oi = 0; oi < outputs * inputs; oi++)
                {
                    for (int y = 0; y < bh; y++)
                    {
                        for (int x = 0; x < bw; x++)
                        {
                            weight[((oi * kh) + y + dy) * kw + x + dx] += w[((oi * bh) + y) * bw + x];
                        }
                    }
                }

                if (TryDecode(convs[c] + ".bias") is { } b)
                {
                    for (int o = 0; o < outputs; o++)
                    {
                        bias[o] += b[o];
                    }
                }
            }

            return (weight, bias);
        });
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
        _collector.Add(WeightInfo.Derived(canonical + ".weight", DataType.F32, shape, () => WeightValues.ToBytes(folded.Value.Weight)));
        _collector.Add(WeightInfo.Derived(canonical + ".bias", DataType.F32, new Shape(outputs), () => WeightValues.ToBytes(folded.Value.Bias)));
    }

    private void Use(params string[] names) => _consumed.UnionWith(names);

    private void UseNorm(string norm) => Use(norm + ".weight", norm + ".bias", norm + ".running_mean", norm + ".running_var");

    // A batch norm as scale γ / √(σ² + ε) and shift β − μ · scale.
    private (float[] Scale, float[] Shift) Norm(string norm)
        => BatchNormValues.ScaleShift(Decode(norm + ".weight"), Decode(norm + ".bias"), Decode(norm + ".running_mean"), Decode(norm + ".running_var"), eps);

    private float[] Decode(string name) => WeightValues.ReadFloats(tensors[name].ToWeightInfo());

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

    /// <summary>
    /// A PP-LCNetV4 backbone configuration as <c>{prefix}backbone.*</c> metadata read by <see cref="PpOcrAdapter"/>: <c>backbone</c> <c>pp_lcnet_v4</c>, <c>.stem</c>,
    /// <c>.stem_strides</c> (transformers' default 2, 1, 1, 2, 1) and <c>.layers</c>.
    /// </summary>
    public static void LcNetV4Metadata(JsonElement backbone, string prefix, IDictionary<string, object> md)
    {
        md[prefix + "backbone"] = "pp_lcnet_v4";
        md[prefix + "backbone.stem"] = backbone.TryGetProperty("stem_type", out var stem) ? stem.GetString() ?? "large" : "large";
        md[prefix + "backbone.stem_strides"] = Strides(backbone, "stem_strides", "2,1,1,2,1");
        md[prefix + "backbone.layers"] = LcNetV4Layout(backbone);
    }

    /// <summary>What a PP-LCNetV4 backbone configuration (#859) has that <see cref="PpLcNetV4Backbone"/> does not support.</summary>
    /// <param name="modelType">The checkpoint's model type, for the messages.</param>
    /// <param name="backbone">The backbone configuration.</param>
    public static IEnumerable<string> ValidateLcNetV4(string? modelType, JsonElement backbone)
    {
        string stem = backbone.TryGetProperty("stem_type", out var st) ? st.GetString() ?? "large" : "large";
        if (stem is not ("large" or "small"))
        {
            yield return $"{modelType}: PP-LCNetV4 stem '{stem}' is not supported.";
        }

        if (stem == "large" && backbone.TryGetProperty("hidden_act", out var act) && act.GetString() != "relu")
        {
            yield return $"{modelType}: a PP-LCNetV4 large stem with activation '{act.GetString()}' is not supported (ReLU).";
        }

        if (backbone.TryGetProperty("use_learnable_affine_block", out var lab) && lab.ValueKind == JsonValueKind.True)
        {
            yield return $"{modelType}: learnable affine blocks in a PP-LCNetV4 backbone are not supported.";
        }

        if (!backbone.TryGetProperty("block_configs", out var blocks) || blocks.ValueKind != JsonValueKind.Array)
        {
            yield return $"{modelType}: the PP-LCNetV4 backbone lists no block_configs.";
        }
    }

    /// <summary>
    /// The PP-LCNetV4 layout (<see cref="PpLcNetV4Backbone.Format"/>) of a backbone configuration's <c>block_configs</c> (kernel, in, out, stride, SE): residual
    /// where the channels stay and the stride is the integer 1, as transformers' <c>PPLCNetV4DepthwiseSeparableConvLayer</c>.
    /// </summary>
    public static string LcNetV4Layout(JsonElement backbone)
        => PpLcNetV4Backbone.Format(backbone.GetProperty("block_configs").EnumerateArray().Select(block => block.EnumerateArray().Select(layer =>
        {
            var stride = layer[3];
            bool residual = stride.ValueKind == JsonValueKind.Number && stride.GetInt32() == 1 && layer[1].GetInt32() == layer[2].GetInt32();
            return stride.ValueKind == JsonValueKind.Array
                ? new PpLcNetV4Backbone.Layer(stride[0].GetInt32(), stride[1].GetInt32(), residual)
                : new PpLcNetV4Backbone.Layer(stride.GetInt32(), stride.GetInt32(), residual);
        })));

    // A layer's stride: an integer (stride 2 skips the depthwise activation in transformers' PPLCNetV3LearnableRepLayer) or [height, width].
    private static PpLcNetV3Backbone.Layer Layer(JsonElement stride)
        => stride.ValueKind == JsonValueKind.Array
            ? new PpLcNetV3Backbone.Layer(stride[0].GetInt32(), stride[1].GetInt32(), true)
            : new PpLcNetV3Backbone.Layer(stride.GetInt32(), stride.GetInt32(), stride.GetInt32() != 2);

    private static readonly (string Key, string Property)[] s_hgNetTables =
    [
        ("stem_channels", "stem_channels"), ("stage_in_channels", "stage_in_channels"), ("stage_mid_channels", "stage_mid_channels"),
        ("stage_out_channels", "stage_out_channels"), ("stage_blocks", "stage_num_blocks"), ("stage_layers", "stage_numb_of_layers"),
        ("stage_downsample", "stage_downsample"), ("stage_light", "stage_light_block"), ("stage_kernels", "stage_kernel_size"),
    ];

    /// <summary>
    /// The HGNetV2 tables of a backbone configuration as <c>{prefix}backbone.*</c> metadata (comma lists, strides as <c>HxW</c> lists), read by
    /// <see cref="PpOcrAdapter"/>; <c>{prefix}backbone</c> = <c>hgnet_v2</c>.
    /// </summary>
    public static void HgNetMetadata(JsonElement backbone, string prefix, IDictionary<string, object> md)
    {
        md[prefix + "backbone"] = "hgnet_v2";
        foreach (var (key, property) in s_hgNetTables)
        {
            if (backbone.TryGetProperty(property, out var values))
            {
                md[prefix + "backbone." + key] = string.Join(',', values.EnumerateArray().Select(v => v.ValueKind switch
                {
                    JsonValueKind.True => "1",
                    JsonValueKind.False => "0",
                    _ => v.GetInt32().ToString(CultureInfo.InvariantCulture),
                }));
            }
        }

        md[prefix + "backbone.stem_strides"] = Strides(backbone, "stem_strides", "2,1,1,2,1");
        md[prefix + "backbone.downsample_strides"] = Strides(backbone, "stage_downsample_strides", "2,2,2,2");
    }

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
    /// <param name="directory">The checkpoint folder.</param>
    /// <param name="mean">The mean when <c>preprocessor_config.json</c> lists none.</param>
    /// <param name="std">The standard deviation when <c>preprocessor_config.json</c> lists none.</param>
    /// <param name="filter">The resize filter (<c>bilinear</c>; the PP-OCRv6 recognizers resize without antialiasing, <c>bilinearnoantialias</c>).</param>
    public static string Processor(string directory, float[] mean, float[] std, string filter = "bilinear")
    {
        var p = Preprocessor(directory);
        float[] Values(string key, float[] fallback) => p is { } config && config.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Array
            ? [.. v.EnumerateArray().Select(x => (float)x.GetDouble())]
            : fallback;
        float rescale = p is { } c && c.TryGetProperty("rescale_factor", out var r) ? (float)r.GetDouble() : 1f / 255f;
        var json = new JsonObject
        {
            ["resizeMode"] = "exact",
            ["filter"] = filter,
            ["rescale"] = rescale,
            ["mean"] = new JsonArray([.. Values("image_mean", mean).Select(v => (JsonNode?)JsonValue.Create(v))]),
            ["std"] = new JsonArray([.. Values("image_std", std).Select(v => (JsonNode?)JsonValue.Create(v))]),
        };
        return json.ToJsonString();
    }

    /// <summary>
    /// A text-line orientation classifier beside a detector folder (#806): a sibling folder whose name contains <c>textline_ori</c> (in a Hugging Face cache a
    /// snapshot of such a repository), PP-LCNet_x1_0 before x0_25.
    /// </summary>
    public static string? OrientationClassifier(string directory)
    {
        var full = Path.GetFullPath(directory).TrimEnd(Path.DirectorySeparatorChar);
        var parent = Path.GetDirectoryName(full);
        // In a Hugging Face cache (hub/models--org--name/snapshots/hash) the siblings are the hub's repository folders.
        if (Path.GetFileName(Path.GetDirectoryName(full) ?? "") == "snapshots")
        {
            parent = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetDirectoryName(full)));
        }

        if (parent is null || !Directory.Exists(parent))
        {
            return null;
        }

        foreach (var candidate in Directory.EnumerateDirectories(parent).Where(d => Path.GetFileName(d).Contains("textline_ori", StringComparison.OrdinalIgnoreCase))
                     .Where(d => !Path.GetFileName(d).EndsWith("_onnx", StringComparison.OrdinalIgnoreCase)).OrderDescending(StringComparer.Ordinal))
        {
            if (File.Exists(Path.Combine(candidate, "config.json")))
            {
                return candidate;
            }

            string snapshots = Path.Combine(candidate, "snapshots");
            if (Directory.Exists(snapshots)
                && Directory.EnumerateDirectories(snapshots).Order(StringComparer.Ordinal).FirstOrDefault(d => File.Exists(Path.Combine(d, "config.json"))) is { } snapshot)
            {
                return snapshot;
            }
        }

        return null;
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
