using System.Collections.Concurrent;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Per-layer tensor names between llama.cpp and the canonical names, by GGUF architecture, for files that name tensors as llama.cpp does
/// without a GGUF file at hand (llama-imatrix files, <see cref="ImportanceMatrixFile"/>). Besides the generic decoder's table
/// (<see cref="DecoderGgufMapping.LayerTensors"/>) it knows the recurrent and hybrid mixers: Mamba / Mamba-2 (<c>ssm_in</c>, <c>ssm_out</c>,
/// ...; granitehybrid, falcon-h1, nemotron_h, plamo2, ...), the LFM2 short convolution, RWKV-6 / RWKV-7 time and channel mixing, and the
/// gated delta-net / delta-attention layers (Qwen3.5 / Qwen3-Next, GigaChat4, Kimi-Linear, Ling 3, GLM-5-Next, Raon-1). Some canonical
/// names have a different llama.cpp name per architecture (<c>linear_attention.out.weight</c> is <c>ssm_out</c> in Qwen3.5 and
/// <c>attn_output</c> in Kimi-Linear; RWKV-6 and RWKV-7 name the decay projections differently), so the architecture decides where it is
/// known.
/// </summary>
internal static class GgufLayerNames
{
    private static readonly ConcurrentDictionary<string, Dictionary<string, string>> s_inverse = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The llama.cpp per-layer suffix of the canonical per-layer suffix <paramref name="canonicalSuffix"/> (<c>ssm.in.weight</c> →
    /// <c>ssm_in.weight</c>), or null when none is known.
    /// </summary>
    /// <param name="canonicalSuffix">The canonical name below <c>layers.N.</c>.</param>
    /// <param name="ggufArchitecture">The GGUF architecture the package came from (<c>general.source_architecture</c>), or null when unknown.</param>
    public static string? GgufSuffix(string canonicalSuffix, string? ggufArchitecture)
        => s_inverse.GetOrAdd(ggufArchitecture ?? "", Inverse).GetValueOrDefault(canonicalSuffix);

    /// <summary>
    /// The llama.cpp tensor names of canonical layer weight <c>layers.{layer}.{canonicalSuffix}</c> for architectures whose GGUF blocks are
    /// not the canonical layers (the pre-mainline fork's <c>zaya</c>: blocks 2i / 2i+1 are layer i's attention / MoE,
    /// <see cref="ZayaGgufMapping"/>), empty when it has none there; null for architectures that keep the layer index (the suffix tables decide).
    /// </summary>
    public static IReadOnlyList<string>? BlockGgufNames(int layer, string canonicalSuffix, string? ggufArchitecture)
        => RenumbersBlocks(ggufArchitecture) ? ZayaGgufMapping.ImatrixGgufNames(layer, canonicalSuffix) : null;

    /// <summary>
    /// The canonical name of <c>blk.{block}.{ggufSuffix}</c> for architectures whose blocks are not the canonical layers (see
    /// <see cref="BlockGgufNames"/>); <paramref name="handled"/> is false for the others.
    /// </summary>
    public static string? BlockCanonicalName(int block, string ggufSuffix, string? ggufArchitecture, out bool handled)
    {
        handled = RenumbersBlocks(ggufArchitecture);
        return handled ? ZayaGgufMapping.ImatrixCanonicalName(block, ggufSuffix) : null;
    }

    private static bool RenumbersBlocks(string? ggufArchitecture)
        => ggufArchitecture is not null && GgufArchitectureMappings.Find(ggufArchitecture.ToLowerInvariant()) is ZayaGgufMapping;

    /// <summary>
    /// The canonical per-layer suffix of the llama.cpp suffix <paramref name="ggufSuffix"/>, or null. The generic decoder's names come first (a
    /// delta-attention architecture's <c>attn_q</c> is the attention's in attention layers), then the architecture's own.
    /// </summary>
    /// <param name="ggufSuffix">The llama.cpp name below <c>blk.N.</c>.</param>
    /// <param name="ggufArchitecture">The GGUF architecture, or null when unknown (every known table is searched).</param>
    public static string? CanonicalSuffix(string ggufSuffix, string? ggufArchitecture)
    {
        if (DecoderGgufMapping.LayerTensors.TryGetValue(ggufSuffix, out var generic))
        {
            return generic;
        }

        foreach (var table in SpecificTables(ggufArchitecture))
        {
            foreach (var (gguf, canonical) in table)
            {
                if (gguf == ggufSuffix)
                {
                    return canonical;
                }
            }
        }

        return null;
    }

    /// <summary>Canonical suffix → llama.cpp suffix: the architecture's own tables first, then the generic decoder's; the first name wins.</summary>
    private static Dictionary<string, string> Inverse(string ggufArchitecture)
    {
        var inverse = new Dictionary<string, string>(StringComparer.Ordinal);
        var tables = ggufArchitecture.Length == 0
            ? SpecificTables(null).Prepend(DecoderGgufMapping.LayerTensors)
            : SpecificTables(ggufArchitecture).Append(DecoderGgufMapping.LayerTensors);
        foreach (var table in tables)
        {
            foreach (var (gguf, canonical) in table)
            {
                inverse.TryAdd(canonical, gguf);
            }
        }

        return inverse;
    }

    /// <summary>
    /// The per-layer tables (GGUF suffix → canonical suffix) of <paramref name="ggufArchitecture"/> beyond the generic decoder's, most specific
    /// first (as the mapping's <c>MapWeightName</c> reads them: a decoder family's overrides such as Grok's dense MLP <c>ffn_*</c> = the shared
    /// expert, the latent decoder's per-architecture tables, Zaya1's router, Inkling / Inkling 2, DeepSeek4); for an unknown architecture those
    /// of every recurrent mapping (Qwen3.5's delta-net names before the latent decoder's, RWKV-7
    /// before RWKV-6).
    /// </summary>
    internal static IEnumerable<IEnumerable<KeyValuePair<string, string>>> SpecificTables(string? ggufArchitecture)
    {
        if (ggufArchitecture is null)
        {
            return
            [
                HybridGgufMapping.LayerTensors, HybridGgufMapping.Plamo2LayerTensors, NemotronHGgufMapping.LayerTensors, Metis16GgufMapping.LayerTensors,
                Qwen35GgufMapping.LayerTensors, LatentDecoderGgufMapping.GigaChat4DeltaTensors, Rwkv7GgufMapping.LayerTensors, Rwkv6GgufMapping.LayerTensors,
                LatentDecoderGgufMapping.DeltaLayerTensors("kimi-linear"),
            ];
        }

        string arch = ggufArchitecture.ToLowerInvariant();
        return GgufArchitectureMappings.Find(arch) switch
        {
            HybridGgufMapping when arch == "plamo2" => [HybridGgufMapping.Plamo2LayerTensors, HybridGgufMapping.LayerTensors],
            HybridGgufMapping when arch == "lfm3" => [HybridGgufMapping.Lfm3LayerTensors, HybridGgufMapping.LayerTensors],
            HybridGgufMapping => [HybridGgufMapping.LayerTensors],
            NemotronHGgufMapping => [NemotronHGgufMapping.LayerTensors],
            Metis16GgufMapping => [Metis16GgufMapping.LayerTensors],
            Qwen35GgufMapping => [Qwen35GgufMapping.LayerTensors],
            Rwkv6GgufMapping => [Rwkv6GgufMapping.LayerTensors],
            Rwkv7GgufMapping => [Rwkv7GgufMapping.LayerTensors],
            LatentDecoderGgufMapping when arch == "gigachat4" => [LatentDecoderGgufMapping.GigaChat4DeltaTensors, LatentDecoderGgufMapping.LayerTensors],
            LatentDecoderGgufMapping =>
            [
                LatentDecoderGgufMapping.DeltaLayerTensors(arch), .. LatentDecoderGgufMapping.ArchitectureLayerTensors(arch), LatentDecoderGgufMapping.LayerTensors,
            ],
            GgufDecoderFamilyMapping { LayerOverrides: { } overrides } => [overrides],
            DecoderGgufMapping when DecoderGgufMapping.ExtendedLayerTensors(arch) is { } extended => [extended],
            Zaya1GgufMapping => [Zaya1GgufMapping.LayerTensors],
            InklingGgufMapping => [InklingGgufMapping.LayerTensors],
            Inkling2GgufMapping => [Inkling2GgufMapping.LayerTensors],
            DeepSeek4GgufMapping => [DeepSeek4GgufMapping.LayerTensors],
            _ => [],
        };
    }
}
