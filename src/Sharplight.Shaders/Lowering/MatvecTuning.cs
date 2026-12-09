using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Per-device choices of the single-row matvecs (decode steps of one row; #1051), set by a backend from what it measured on the device's
/// GPU family (Metal: <c>MetalMatvecTuning</c>). <see cref="Default"/> is the layout every target had before.
/// </summary>
internal sealed record MatvecTuning
{
    /// <summary>The split-K <c>matvec_sk</c> with its default subgroups, 8-weight steps.</summary>
    public static MatvecTuning Default { get; } = new();

    /// <summary>
    /// Weight formats (<see cref="DataType"/> names, case-insensitive, or <c>all</c>) whose single rows of plain (not row-invariant) compiles
    /// run the rows-per-subgroup matvec <c>matvec_nr</c> (llama.cpp's mul_mv layout) instead of <c>matvec_sk</c>; empty for none.
    /// </summary>
    public IReadOnlySet<string> RowsPerSubgroupFormats { get; init; } = new HashSet<string>();

    /// <summary>Output rows per subgroup of <c>matvec_nr</c> (<c>MV_NR_R0</c>; llama.cpp's Q4_0: 4).</summary>
    public int RowsPerSubgroup { get; init; } = 4;

    /// <summary>Subgroups per workgroup of <c>matvec_nr</c> (<c>MV_NR_SG</c>; llama.cpp's Q4_0: 2).</summary>
    public int RowsPerSubgroupSubgroups { get; init; } = 2;

    /// <summary>
    /// Subgroups per output row of <c>matvec_sk</c> and of each <c>matvec_sk_multi</c> member (<c>MV_SK_SG</c>, 1, 2, 4 or 8), or null for
    /// the default rule (8 up to 2048 rows or from K = 12288, else 4).
    /// </summary>
    public int? SplitKSubgroups { get; init; }

    /// <summary>Fewest weight columns (K) that <see cref="SplitKSubgroups"/> applies to; narrower matrices keep the default rule.</summary>
    public long SplitKSubgroupsMinK { get; init; }

    /// <summary>
    /// Q4_0 split-K steps of half a block (<c>MV_Q4_HALF</c>: one 8-byte code load and one scale load per 16 weights; CUDA C++ always has them),
    /// in every split-K matvec of the compile, so single rows and row-invariant buckets keep one step. 0: the 8-weight groups; 1: half-block
    /// steps with every weight decoded as before (<c>d * (q - 8)</c>); 2 (#2478): the codes decoded four at a time as
    /// <see cref="GroupRunSteps"/> 3 (a mask and one <c>unpack_unorm4x8_to_float</c> per four weights, the block's scale on the sums of the
    /// two nibble groups and <c>-8 d</c> times the sum of the step's activations; rounds differently).
    /// </summary>
    public int Q4HalfSteps { get; init; }

    /// <summary>
    /// NVFP4 split-K steps of one 16-value sub-block (<c>MV_FP4_SUB</c>, #1311: one scale decode and one 8-byte code load per 16 weights, the
    /// codes decoded through half bits; NVFP4, NVFP4_GS and their planar forms), in every split-K matvec of the compile like <see cref="Q4HalfSteps"/>.
    /// </summary>
    public bool Fp4SubBlockSteps { get; init; }

    /// <summary>
    /// Split-K steps of one whole 32-value sub-block for ggml's grid formats IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S (<c>MV_IQ_SUB</c>, #1298:
    /// the 2-byte aligned block's scale, sign word and index bytes loaded once per 32 weights instead of once per 8, the sub-block scale
    /// applied per 8-weight group), in every split-K matvec of the compile like <see cref="Q4HalfSteps"/>.
    /// </summary>
    public bool GridSubBlockSteps { get; init; }

    /// <summary>
    /// Q4_1_G64 (MLX affine 4-bit, group 64) split-K steps of one 8-byte run of codes (<c>MV_G64_SUB</c>, #2465: two 32-bit code loads and one
    /// load of the block's scale and offset per 16 weights instead of 8 byte loads and a scale / offset load per 8), in every split-K matvec
    /// of the compile like <see cref="Q4HalfSteps"/>, and in <c>matvec_nr</c>. 0: the 8-weight groups; 1: run steps with every weight decoded as
    /// before (<c>d * q + m</c>); 2: run steps with the block's scale and offset applied to the sums (<c>d * sum(q x) + m * sum(x)</c>, one
    /// multiply-add per weight less; rounds differently); 3 (#2473): as 2 with the codes decoded four at a time, a mask and one
    /// <c>unpack_unorm4x8_to_float</c> per four weights instead of a shift, a mask and a conversion per weight (the codes as q / 255, the
    /// high nibbles in place as 16 q / 255, with 255 and 255 / 16 in the groups' scales; rounds differently again). Same step time on the
    /// Apple M6 (memory-bound), less GPU power with every form: Qwen3-4B 4-bit at depth 0 10.5 / 8.2 / 7.6 / 6.8 W (docs/benchmarks/2465.md,
    /// 2473.md).
    /// </summary>
    public int GroupRunSteps { get; init; }

    /// <summary>
    /// ggml Q4_K / Q5_K / Q6_K split-K steps of one 8-byte run of codes (<c>MV_KQ_SUB</c>, #2474), in every split-K matvec of the compile like
    /// <see cref="Q4HalfSteps"/>. Q4_K: 16 weights of two sub-blocks from two 32-bit code loads and one decode of both sub-blocks' 6-bit
    /// scales and mins (the super-block header as four words), instead of 8 byte loads and a scale / min decode from byte loads per 8
    /// weights. Q6_K: 16 weights of two quarters of a 128-value half (one <c>ql</c> run and its <c>qh</c> bytes, the half's scales as two words).
    /// 0: the 8-weight groups; 1: run steps with every weight decoded as before; 2: run steps with each group's scale applied to its sum
    /// and Q4_K's min to the sum of the group's activations (rounds differently); 3 (#2478): as 2 with the codes decoded four at a time, as
    /// <see cref="GroupRunSteps"/> 3 (Q4_K: a mask and one <c>unpack_unorm4x8_to_float</c> per four weights; Q6_K: the four 6-bit codes of a
    /// word assembled as bytes <c>4 q</c> with word operations, one unpack, and the 32 subtracted from the four at once); 4: as 3 with
    /// Q6_K's 32 through the sum of the group's activations, like Q4_K's min. Q5_K (#2476) takes Q4_K's step with the fifth bit from two
    /// words of its <c>qh</c> bytes (3 / 4: both groups as bytes <c>8 q</c>). On the Apple M6 the Q4_K and Q5_K groups were clock-bound
    /// (GPU at P12-P13): docs/benchmarks/2474.md, 2476.md.
    /// </summary>
    public int KQuantRunSteps { get; init; }

    /// <summary>
    /// Q8_1_G64 / Q8_1B_G64 / Q6_1_G64 (MLX affine 8-bit / 6-bit, group 64) split-K steps with the codes decoded four at a time
    /// (<c>MV_G64B_SUB</c>, #2486), in every split-K matvec of the compile like <see cref="Q4HalfSteps"/>: one
    /// <c>unpack_unorm4x8_to_float</c> per four weights (8-bit: the code word as it is; 6-bit: the four codes assembled as bytes
    /// <c>4 q</c> with word operations) and the block's scale and offset applied to the sums (<c>d * sum(q x) + m * sum(x)</c>), instead of
    /// a shift, a mask, a conversion and a multiply-add per weight. 0: the 8-weight groups decoded per weight; 1: steps of one 8-weight
    /// group; 2: steps of 16 weights with one load of the block's scale and offset (8-bit: two consecutive groups; 6-bit: one 8-byte run
    /// of <c>ql</c>, its low and high nibbles, with the run's <c>qh</c> bytes loaded once). Rounds differently from 0.
    /// docs/benchmarks/2486.md.
    /// </summary>
    public int GroupByteSteps { get; init; }

    /// <summary>Further macros of the single-row matvecs (kernel experiments).</summary>
    public IReadOnlyDictionary<string, string> ExtraMacros { get; init; } = new Dictionary<string, string>();

    /// <summary>True when <paramref name="type"/> is one of <see cref="RowsPerSubgroupFormats"/>.</summary>
    public bool RowsPerSubgroupFor(DataType type)
        => RowsPerSubgroupFormats.Any(f => f.Equals("all", StringComparison.OrdinalIgnoreCase) || f.Equals(type.ToString(), StringComparison.OrdinalIgnoreCase));

    /// <summary>A short description of the non-default choices (load logs, benchmark notes), or "default".</summary>
    public string Describe()
    {
        var parts = new List<string>();
        if (RowsPerSubgroupFormats.Count > 0)
        {
            parts.Add($"matvec_nr {string.Join("/", RowsPerSubgroupFormats.Order(StringComparer.Ordinal))} r0={RowsPerSubgroup} sg={RowsPerSubgroupSubgroups}");
        }

        if (SplitKSubgroups is { } sg)
        {
            parts.Add($"matvec_sk sg={sg}{(SplitKSubgroupsMinK > 0 ? $" from K={SplitKSubgroupsMinK}" : "")}");
        }

        if (Q4HalfSteps != 0)
        {
            parts.Add(Q4HalfSteps == 2 ? "q4_0 half-block steps, codes unpacked four at a time" : "q4_0 half-block steps");
        }

        if (Fp4SubBlockSteps)
        {
            parts.Add("nvfp4 sub-block steps");
        }

        if (GridSubBlockSteps)
        {
            parts.Add("iq2 / iq3 sub-block steps");
        }

        if (GroupRunSteps != 0)
        {
            parts.Add(GroupRunSteps switch
            {
                3 => "q4_1_g64 run steps, codes unpacked four at a time, scale and offset on the sums",
                2 => "q4_1_g64 run steps, scale and offset on the sums",
                _ => "q4_1_g64 run steps",
            });
        }

        if (KQuantRunSteps != 0)
        {
            parts.Add(KQuantRunSteps switch
            {
                4 => "q4_k / q5_k / q6_k run steps, codes unpacked four at a time, scales, mins and q6_k's 32 on the sums",
                3 => "q4_k / q5_k / q6_k run steps, codes unpacked four at a time, scales and mins on the sums",
                2 => "q4_k / q5_k / q6_k run steps, scales and mins on the sums",
                _ => "q4_k / q5_k / q6_k run steps",
            });
        }

        if (GroupByteSteps != 0)
        {
            parts.Add(GroupByteSteps == 2
                ? "q8_1_g64 / q6_1_g64 16-weight steps, codes unpacked four at a time, scale and offset on the sums"
                : "q8_1_g64 / q6_1_g64 group steps, codes unpacked four at a time, scale and offset on the sums");
        }

        if (ExtraMacros.Count > 0)
        {
            parts.Add("macros " + string.Join(",", ExtraMacros.Select(kv => $"{kv.Key}={kv.Value}")));
        }

        return parts.Count == 0 ? "default" : string.Join(", ", parts);
    }
}
