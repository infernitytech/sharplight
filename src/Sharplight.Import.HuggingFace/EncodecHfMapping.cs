using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face EnCodec (<c>encodec</c>: EncodecModel; the causal mono 24 kHz codec with weight-normalized convolutions and the non-causal stereo 48 kHz codec
/// with time group norms, 1 s chunks and per-chunk scales) → canonical <c>encodec</c> (documented on <c>EncodecAdapter</c>). Weight normalization is folded
/// (<c>weight_g</c> and <c>weight_v</c> become <c>weight</c>; plain <c>.conv.weight</c> loses its <c>.conv</c>, group norms stay <c>.norm.weight</c> /
/// <c>.norm.bias</c>), the two LSTM bias vectors of a layer are summed into <c>bias_l{n}</c>, and the codebooks are the <c>quantizer.layers.{i}.codebook.embed</c>
/// weights (the EMA training buffers are dropped). Chunking follows the config's <c>chunk_length</c> / <c>chunk_stride</c> properties.
/// </summary>
internal sealed class EncodecHfMapping : IHfArchitectureMapping
{
    private static readonly Regex s_norm = new(@"^(.+)\.conv\.weight_(g|v)$", RegexOptions.CultureInvariant);

    /// <inheritdoc/>
    public string Architecture => "encodec";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["encodec"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig c)
    {
        if ((c.GetString("norm_type") ?? "weight_norm") is not ("weight_norm" or "time_group_norm"))
        {
            yield return $"encodec: norm_type '{c.GetString("norm_type")}' is not supported (weight_norm or time_group_norm).";
        }

        if ((c.GetString("pad_mode") ?? "reflect") != "reflect")
        {
            yield return "encodec: only reflect padding is supported.";
        }

        if (c.GetInt("audio_channels") is < 1 or > 2)
        {
            yield return "encodec: only mono and stereo models are supported.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        string a = Architecture + ".";
        long[] ratios = [.. c.Get("upsampling_ratios")!.Value.EnumerateArray().Select(v => v.GetInt64())];
        int codebookSize = c.Int("codebook_size");
        int sampleRate = c.Int("sampling_rate");
        long hop = ratios.Aggregate(1L, (x, y) => x * y);
        double frameRate = Math.Ceiling(sampleRate / (double)hop);
        double[] bandwidths = c.Get("target_bandwidths") is { ValueKind: JsonValueKind.Array } list ? [.. list.EnumerateArray().Select(v => v.GetDouble())] : [];
        double bitsPerCodebook = Math.Log2(codebookSize) * frameRate;
        int count = bandwidths.Length == 0 ? 0 : (int)Math.Floor(bandwidths.Max() * 1000 / bitsPerCodebook);
        // transformers' EncodecConfig.chunk_length / chunk_stride.
        int chunk = c.Get("chunk_length_s") is { ValueKind: JsonValueKind.Number } seconds ? (int)(seconds.GetDouble() * sampleRate) : 0;
        int stride = chunk > 0 && c.Get("overlap") is { ValueKind: JsonValueKind.Number } overlap ? Math.Max(1, (int)((1.0 - overlap.GetDouble()) * chunk)) : chunk;
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "sample_rate"] = sampleRate,
            [a + "hidden_size"] = c.Int("hidden_size"),
            [a + "num_filters"] = c.Int("num_filters"),
            [a + "kernel_size"] = c.Int("kernel_size"),
            [a + "last_kernel_size"] = c.Int("last_kernel_size"),
            [a + "residual_kernel_size"] = c.Int("residual_kernel_size"),
            [a + "dilation_growth_rate"] = c.Int("dilation_growth_rate"),
            [a + "residual_layers"] = c.Int("num_residual_layers"),
            [a + "compress"] = c.Int("compress"),
            [a + "lstm_layers"] = c.Int("num_lstm_layers"),
            [a + "upsampling_ratios"] = ratios,
            [a + "codebook_size"] = codebookSize,
            [a + "codebook_dim"] = c.Int("codebook_dim"),
            [a + "codebook_count"] = count,
            [a + "default_codebooks"] = (int)Math.Clamp(Math.Floor(6.0 * 1000 / bitsPerCodebook), 1, Math.Max(count, 1)),
            [a + "conv_shortcut"] = c.GetBool("use_conv_shortcut") ?? true,
            [a + "causal"] = c.GetBool("use_causal_conv") ?? true,
            [a + "audio_channels"] = c.GetInt("audio_channels") ?? 1,
            [a + "time_group_norm"] = c.GetString("norm_type") == "time_group_norm",
            [a + "chunk_length"] = chunk,
            [a + "chunk_stride"] = stride,
            [a + "normalize"] = c.GetBool("normalize") ?? false,
        };
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        var collector = new HfWeightCollector();
        int count = (int)Math.Floor(c.Get("target_bandwidths")!.Value.EnumerateArray().Max(v => v.GetDouble()) * 1000 / (Math.Log2(c.Int("codebook_size")) * Math.Ceiling(c.Int("sampling_rate")
            / (double)c.Get("upsampling_ratios")!.Value.EnumerateArray().Aggregate(1L, (x, v) => x * v.GetInt64()))));
        foreach (var (name, tensor) in tensors)
        {
            if (name.EndsWith(".cluster_size", StringComparison.Ordinal) || name.EndsWith(".embed_avg", StringComparison.Ordinal) || name.EndsWith(".inited", StringComparison.Ordinal))
            {
                continue;
            }

            if (s_norm.Match(name) is { Success: true } norm)
            {
                if (norm.Groups[2].Value == "g")
                {
                    string stem = norm.Groups[1].Value;
                    collector.Add(WeightNormFolding.Fold(tensor.ToWeightInfo(), tensors[stem + ".conv.weight_v"].ToWeightInfo(), stem + ".weight"));
                }

                continue;
            }

            if (name.EndsWith(".conv.bias", StringComparison.Ordinal) || name.EndsWith(".conv.weight", StringComparison.Ordinal))
            {
                collector.Add(WeightTransforms.Plain(tensor.ToWeightInfo(), name.Replace(".conv.", ".", StringComparison.Ordinal)));
            }
            else if (name.EndsWith(".norm.weight", StringComparison.Ordinal) || name.EndsWith(".norm.bias", StringComparison.Ordinal))
            {
                collector.Add(WeightTransforms.Plain(tensor.ToWeightInfo(), name));
            }
            else if (Regex.Match(name, @"^(.+\.lstm)\.bias_ih_l(\d+)$") is { Success: true } lstm)
            {
                string n = lstm.Groups[2].Value;
                collector.Add(WeightNormFolding.Sum(tensor.ToWeightInfo(), tensors[$"{lstm.Groups[1].Value}.bias_hh_l{n}"].ToWeightInfo(), $"{lstm.Groups[1].Value}.bias_l{n}"));
            }
            else if (name.Contains(".lstm.bias_hh_l", StringComparison.Ordinal))
            {
                continue;
            }
            else if (name.Contains(".lstm.weight_", StringComparison.Ordinal))
            {
                collector.Add(WeightTransforms.Plain(tensor.ToWeightInfo(), name));
            }
            else if (Regex.IsMatch(name, @"^quantizer\.layers\.\d+\.codebook\.embed$"))
            {
                if (int.Parse(name.Split('.')[2], System.Globalization.CultureInfo.InvariantCulture) < count)
                {
                    collector.Add(WeightTransforms.Plain(tensor.ToWeightInfo(), name));
                }
            }
            else
            {
                collector.AddUnmapped(name);
            }
        }

        collector.ThrowIfUnmapped(c.ModelType);
        return collector.Weights;
    }
}
