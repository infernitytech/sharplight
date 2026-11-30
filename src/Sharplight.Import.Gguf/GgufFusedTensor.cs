using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// A per-layer GGUF tensor that the importer splits into several canonical weights of the same input (<see cref="IGgufSplitMapping"/>):
/// <c>blk.N.ssm_ba.weight</c> → <c>layers.N.linear_attention.beta.weight</c> + <c>layers.N.linear_attention.alpha.weight</c>. llama-imatrix
/// holds one entry for it, the engine one per part (<see cref="ImportanceMatrixFile"/>).
/// </summary>
/// <remarks>
/// Whether a file stores the fused tensor or its parts depends on its converter (Qwen3.5: both exist), so the importer records the splits of
/// each file in <see cref="CanonicalKeys.SourceFusedTensors"/>; architectures that are always fused are known here for packages without the record.
/// </remarks>
/// <param name="Suffix">The GGUF name below <c>blk.N.</c>.</param>
/// <param name="Parts">The canonical names below <c>layers.N.</c>.</param>
internal sealed record GgufFusedTensor(string Suffix, IReadOnlyList<string> Parts)
{
    /// <summary>Tensors that are always fused in the files of an architecture.</summary>
    private static readonly Dictionary<string, GgufFusedTensor[]> s_always = new(StringComparer.OrdinalIgnoreCase)
    {
        ["qwen3next"] = [new("ssm_ba.weight", ["linear_attention.beta.weight", "linear_attention.alpha.weight"])],
        ["plamo2"] =
        [
            new("attn_qkv.weight", ["attention.q.weight", "attention.k.weight", "attention.v.weight"]),
            new("ffn_up.weight", ["mlp.gate.weight", "mlp.up.weight"]),
        ],
    };

    /// <summary>Fused names that stand for the same parts in every architecture that has them: they need no architecture when reading.</summary>
    private static readonly GgufFusedTensor[] s_unambiguous =
    [
        .. s_always["qwen3next"],
        new("ssm_beta_alpha.weight", ["linear_attention.beta.weight", "linear_attention.alpha.weight"]),
        new("attn_qkv_gate.weight", ["linear_attention.qkv.weight", "linear_attention.z.weight"]),
        new("hc_attn_down_inject.weight", ["attention_hc.down.weight", "attention_hc.inject.weight"]),
        new("hc_ffn_down_inject.weight", ["ffn_hc.down.weight", "ffn_hc.inject.weight"]),
    ];

    /// <summary>
    /// Fused names that other architectures use for one weight: read as fused only for the parts the package has and the file has no entry of
    /// their own for (all parts multiply the same input).
    /// </summary>
    private static readonly GgufFusedTensor[] s_common =
    [
        .. s_always["plamo2"],
        new("ffn_up_shexp.weight", ["mlp.shared.gate.weight", "mlp.shared.up.weight"]),
    ];

    /// <summary>The tensors to write fused: the package's record, or the architecture's always fused ones for packages without one.</summary>
    /// <param name="ggufArchitecture">The GGUF architecture the package came from, or null when unknown.</param>
    /// <param name="recorded">The package's <see cref="CanonicalKeys.SourceFusedTensors"/>, or null.</param>
    public static IReadOnlyList<GgufFusedTensor> ToWrite(string? ggufArchitecture, IReadOnlyList<string>? recorded)
        => recorded is { Count: > 0 } ? [.. recorded.Select(Parse)] : Always(ggufArchitecture);

    /// <summary>The tensors to read as fused, most specific first (the package's record, the architecture's, then those known by name).</summary>
    /// <param name="ggufArchitecture">The GGUF architecture the package came from, or null when unknown.</param>
    /// <param name="recorded">The package's <see cref="CanonicalKeys.SourceFusedTensors"/>, or null.</param>
    /// <param name="hasWeightNames">Whether the package's weight names are known, so that parts it does not have are left out.</param>
    public static IEnumerable<GgufFusedTensor> ToRead(string? ggufArchitecture, IReadOnlyList<string>? recorded, bool hasWeightNames)
        => (recorded ?? []).Select(Parse).Concat(Always(ggufArchitecture)).Concat(s_unambiguous).Concat(hasWeightNames ? s_common : []);

    private static GgufFusedTensor[] Always(string? ggufArchitecture)
        => ggufArchitecture is null ? [] : s_always.GetValueOrDefault(ggufArchitecture) ?? [];

    /// <summary>
    /// The split of <paramref name="tensor"/> into <paramref name="parts"/>, or null when it is not a per-layer matrix cut into rows of the
    /// same input width (biases, vectors and stacked tensors have no shared importance entry).
    /// </summary>
    /// <param name="ggufName">The tensor's name in the file.</param>
    /// <param name="tensor">The tensor.</param>
    /// <param name="parts">What the mapping split it into.</param>
    public static GgufFusedTensor? Of(string ggufName, WeightInfo tensor, IReadOnlyList<WeightInfo> parts)
    {
        var m = GgufTensorNames.Block().Match(ggufName);
        string prefix = $"layers.{m.Groups[1].Value}.";
        if (!m.Success || parts.Count < 2 || tensor.Shape.Rank != 2
            || parts.Any(p => p.Shape.Rank != 2 || p.Shape[1].Fixed != tensor.Shape[1].Fixed || !p.Name.StartsWith(prefix, StringComparison.Ordinal)))
        {
            return null;
        }

        return new GgufFusedTensor(m.Groups[2].Value, [.. parts.Select(p => p.Name[prefix.Length..])]);
    }

    /// <summary>The form <see cref="CanonicalKeys.SourceFusedTensors"/> stores: <c>suffix=part,part</c>.</summary>
    public string Format() => $"{Suffix}={string.Join(',', Parts)}";

    private static GgufFusedTensor Parse(string text)
    {
        int separator = text.IndexOf('=');
        return separator > 0
            ? new GgufFusedTensor(text[..separator], text[(separator + 1)..].Split(','))
            : throw new InvalidDataException($"{CanonicalKeys.SourceFusedTensors}: '{text}' is not 'tensor=part,part'.");
    }
}
