using System.Text.Json;
using Sharplight.Import.Safetensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The KV cache quantization a checkpoint declares (<see cref="Models.CanonicalKeys.KvCacheQuantization"/>, #1023): NVIDIA ModelOpt's
/// <c>kv_cache_quant_algo</c> (in <c>hf_quant_config.json</c> or a <c>quant_method modelopt</c> <c>quantization_config</c>) and
/// compressed-tensors' <c>kv_cache_scheme</c> (<c>num_bits</c>, <c>type</c>; also written by ModelOpt's exporter).
/// </summary>
/// <remarks>
/// vLLM serves such checkpoints with an FP8 KV cache by default (<c>--kv-cache-dtype auto</c> follows the checkpoint), E4M3 codes of the
/// values divided by the static per-tensor <c>k_scale</c> / <c>v_scale</c>. Where those are all 1 (or absent; <see cref="UnitScales"/>,
/// recorded as <see cref="Models.CanonicalKeys.KvCacheUnitScales"/>) Sharplight builds the same cache, <c>f8e4m3</c> (#1956); where they are
/// calibrated scales (<see cref="PerLayerScales"/>) the same cache with one scale per layer (#1975; per-head scales, compressed-tensors'
/// <c>strategy: attn_head</c>, as their maximum, #1979); otherwise (unusable scales, or two different ones for one layer) its
/// <c>f8e4m3_b32</c> cache, which scales every 32 values of a row dynamically.
/// </remarks>
internal static class HfKvCacheScheme
{
    /// <summary>The 8-bit float (E4M3) KV cache.</summary>
    public const string Fp8 = "fp8";

    /// <summary>
    /// The declared KV cache quantization: <see cref="Fp8"/>, the checkpoint's own token in lower case for another one (e.g. ModelOpt's
    /// <c>nvfp4</c>, compressed-tensors' <c>int8</c>), or null when the checkpoint declares none.
    /// </summary>
    /// <param name="config">The checkpoint config.</param>
    /// <param name="modelOpt">The root of <c>hf_quant_config.json</c>, when the checkpoint has one.</param>
    public static string? Declared(HfConfig config, JsonElement? modelOpt)
    {
        if (modelOpt is { ValueKind: JsonValueKind.Object } root && root.TryGetProperty("quantization", out var producer)
            && producer.ValueKind == JsonValueKind.Object && FromSettings(producer) is { } fromModelOpt)
        {
            return fromModelOpt;
        }

        return config.TryGetQuantization("quantization_config", out var settings) ? FromSettings(settings) : null;
    }

    /// <summary>
    /// True when every static per-tensor KV cache scale of the checkpoint (tensors named <c>*.k_scale</c> / <c>*.v_scale</c>) is 1, or it has
    /// none: an <c>f8e4m3</c> cache (codes of the values themselves) then holds what vLLM's FP8 cache holds.
    /// </summary>
    /// <param name="tensors">The checkpoint's tensors by name.</param>
    public static bool UnitScales(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        foreach (var (name, tensor) in tensors)
        {
            if ((name.EndsWith(".k_scale", StringComparison.Ordinal) || name.EndsWith(".v_scale", StringComparison.Ordinal))
                && tensor.DecodeScales().Any(static s => s != 1f))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// The checkpoint's static KV cache scales by layer (#1975): for tensors <c>…layers.{i}.….k_scale</c> / <c>….v_scale</c>, arrays indexed
    /// by layer i (1 where a layer has none), for <see cref="Models.CanonicalKeys.KvCacheKeyScales"/> /
    /// <see cref="Models.CanonicalKeys.KvCacheValueScales"/>. A tensor of several values (compressed-tensors' <c>strategy: attn_head</c>, one
    /// scale per KV head, #1979) gives its maximum: an <c>f8e4m3</c> cache has one scale per layer, and the largest head scale is what a
    /// per-tensor calibration of the same activations gives (the tensor's amax / 448 is the largest head's), so no head's codes saturate and
    /// the other heads only lose range at the subnormal end. Null when there are no such tensors, when any value is not positive and finite,
    /// or when a layer has two different scales of the same kind. Tensors outside <c>layers.{i}</c> (e.g. <c>mtp.layers.{i}</c>, vision
    /// towers) are not layers of the decoder: their caches keep scale 1 and they are ignored here.
    /// </summary>
    /// <param name="tensors">The checkpoint's tensors by name.</param>
    public static (float[] Keys, float[] Values)? PerLayerScales(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var keys = new Dictionary<int, float>();
        var values = new Dictionary<int, float>();
        foreach (var (name, tensor) in tensors)
        {
            bool key = name.EndsWith(".k_scale", StringComparison.Ordinal);
            if (!key && !name.EndsWith(".v_scale", StringComparison.Ordinal))
            {
                continue;
            }

            var scales = tensor.DecodeScales();
            if (scales.Length == 0 || !scales.All(Models.KvCacheScales.Usable))
            {
                return null;
            }

            float scale = scales.Max();

            if (DecoderLayer(name) is not { } layer)
            {
                continue;
            }

            var into = key ? keys : values;
            if (into.TryGetValue(layer, out float seen) && seen != scale)
            {
                return null;
            }

            into[layer] = scale;
        }

        if (keys.Count == 0 && values.Count == 0)
        {
            return null;
        }

        int count = keys.Keys.Concat(values.Keys).Max() + 1;
        float[] Array(Dictionary<int, float> byLayer) => [.. Enumerable.Range(0, count).Select(i => byLayer.GetValueOrDefault(i, 1f))];
        return (Array(keys), Array(values));
    }

    /// <summary>
    /// Whether <paramref name="name"/> is a zero point of a quantized attention input or KV cache (<c>….q_zero_point</c>,
    /// <c>….k_zero_point</c>, <c>….v_zero_point</c>; llm-compressor writes them beside <c>q_scale</c> / <c>k_scale</c> / <c>v_scale</c>, e.g.
    /// for <c>strategy: attn_head</c>, #2385). The runtime does not use them: a symmetric scheme's are all zero
    /// (<see cref="RequireZeroAttentionZeroPoints"/>).
    /// </summary>
    public static bool IsAttentionZeroPoint(string name)
        => name.EndsWith(".q_zero_point", StringComparison.Ordinal) || name.EndsWith(".k_zero_point", StringComparison.Ordinal)
            || name.EndsWith(".v_zero_point", StringComparison.Ordinal);

    /// <summary>
    /// Checks that every attention / KV cache zero point of the checkpoint (<see cref="IsAttentionZeroPoint"/>) is zero, as a symmetric scheme
    /// writes them, so dropping them loses nothing (#2385).
    /// </summary>
    /// <param name="tensors">The checkpoint's tensors by name.</param>
    /// <exception cref="NotSupportedException">A zero point is not zero (an asymmetric KV cache or attention quantization, which Sharplight
    /// does not support), or its dtype cannot be read.</exception>
    public static void RequireZeroAttentionZeroPoints(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        foreach (var (name, tensor) in tensors)
        {
            if (IsAttentionZeroPoint(name) && !ZeroPointValues(tensor).All(static z => z == 0))
            {
                throw new NotSupportedException(
                    $"{name}: nonzero zero point — asymmetric KV cache / attention quantization is not supported (only symmetric schemes).");
            }
        }
    }

    /// <summary>The values of a zero-point tensor: a float dtype, or 8 / 32-bit integers (integer schemes' zero points).</summary>
    private static unsafe double[] ZeroPointValues(SafetensorsTensor tensor)
    {
        int width = tensor.DType switch { "I8" or "U8" => 1, "I32" => 4, _ => 0 };
        if (width == 0)
        {
            return [.. tensor.DecodeScales().Select(static z => (double)z)];
        }

        byte* data = tensor.Pointer;
        var values = new double[tensor.ByteLength / width];
        for (long i = 0; i < values.LongLength; i++)
        {
            values[i] = tensor.DType switch { "I8" => ((sbyte*)data)[i], "U8" => data[i], _ => ((int*)data)[i] };
        }

        return values;
    }

    /// <summary>
    /// Layer i of a tensor named <c>[model.][language_model.]layers.{i}.…</c> (the decoder's layers, as the mappings name them
    /// <c>layers.{i}</c>), else null.
    /// </summary>
    private static int? DecoderLayer(string name)
    {
        const string Marker = "layers.";
        int at = name.IndexOf(Marker, StringComparison.Ordinal);
        if (at < 0 || (at > 0 && name[..at] is not ("model." or "model.language_model." or "language_model.model." or "language_model.")))
        {
            return null;
        }

        int start = at + Marker.Length, end = name.IndexOf('.', start);
        return end > start && int.TryParse(name.AsSpan(start, end - start), System.Globalization.NumberStyles.None,
            System.Globalization.CultureInfo.InvariantCulture, out int layer) ? layer : null;
    }

    private static string? FromSettings(JsonElement settings)
    {
        if (settings.TryGetProperty("kv_cache_quant_algo", out var algorithm) && algorithm.ValueKind == JsonValueKind.String
            && algorithm.GetString() is { Length: > 0 } name && !name.Equals("none", StringComparison.OrdinalIgnoreCase))
        {
            return name.StartsWith("FP8", StringComparison.OrdinalIgnoreCase) ? Fp8 : name.ToLowerInvariant();
        }

        if (settings.TryGetProperty("kv_cache_scheme", out var scheme) && scheme.ValueKind == JsonValueKind.Object)
        {
            int bits = scheme.TryGetProperty("num_bits", out var b) && b.ValueKind == JsonValueKind.Number ? b.GetInt32() : 0;
            string type = scheme.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString()!.ToLowerInvariant() : "";
            return (bits, type) switch
            {
                (8, "float") => Fp8,
                (0, "") => null,
                _ => $"{type}{bits}",
            };
        }

        return null;
    }
}
