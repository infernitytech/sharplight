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
/// recorded as <see cref="Models.CanonicalKeys.KvCacheUnitScales"/>) Sharplight builds the same cache, <c>f8e4m3</c> (#1956); otherwise its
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
