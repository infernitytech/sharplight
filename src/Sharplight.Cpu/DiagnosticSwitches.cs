namespace Sharplight.Cpu;

/// <summary>
/// Every <c>SHARPLIGHT_CPU_*</c> environment switch read by the CPU provider, read once per process. The defaults are the shipped
/// behavior. <c>SHARPLIGHT_CPU_ISA</c> is documented on <see cref="CpuIsa"/>.
/// <list type="bullet">
/// <item><c>SHARPLIGHT_CPU_THREADS=n</c>: degree of parallelism (default: processor count).</item>
/// <item><c>SHARPLIGHT_CPU_SPIN_US=n</c>: microseconds a pool thread spins before sleeping.</item>
/// <item><c>SHARPLIGHT_CPU_NO_FUSION=1</c>: disable elementwise fusion into producing ops.</item>
/// <item><c>SHARPLIGHT_CPU_NO_PREPACK=1</c>: do not keep a packed copy of static f32 matmul weights.</item>
/// <item><c>SHARPLIGHT_CPU_NO_GEMM_L2=1</c>: no L2 row blocking of GEMMs on prepacked f32 weights (one panel over all rows per task).</item>
/// <item><c>SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1</c>: GEMMs on prepacked f32 weights whose packed operands exceed the L3 budget run all of K in one pass (no K chunks).</item>
/// <item><c>SHARPLIGHT_CPU_GEMM_MIN_ROWS=n</c>: override the row thresholds from which matmul takes the GEMM path.</item>
/// <item><c>SHARPLIGHT_CPU_NO_PAIR=1|true</c>: lower the gate and up expert projections of a layer separately instead of as one pair.</item>
/// <item><c>SHARPLIGHT_CPU_PROFILE=1|true|min</c>: per-op timing report (<c>min</c>: minimum per op instance).</item>
/// <item><c>SHARPLIGHT_CPU_NO_POOL_SEPARABLE=1</c>: channels-last pooling always runs the direct window loop (no separable row / column passes).</item>
/// <item><c>SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1</c>: channel concats copy every input (producers never write into the concat's buffer).</item>
/// <item><c>SHARPLIGHT_CPU_NO_CONV_PREFETCH=1</c>: the channels-last conv does not prefetch the next weight chunk into L2 (it does for tasks that stream weights larger than L2).</item>
/// <item><c>SHARPLIGHT_CPU_WINOGRAD=auto|n|0</c>: from which batch (0: never) 3x3 stride-1 channels-last convs run by Winograd F(4x4, 3x3) (<see cref="WinogradConvOp.Policy"/>).</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary>True when elementwise fusion is disabled.</summary>
    public static readonly bool NoFusion = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_FUSION") == "1";

    /// <summary>
    /// True when producers of channel-concat inputs always write buffers of their own (<c>SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1</c>),
    /// as before #291; the concat then copies every input.
    /// </summary>
    public static readonly bool NoConcatInPlace = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE") == "1";

    /// <summary>True when matmul weight prepacking is disabled.</summary>
    public static readonly bool NoPrepack = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_PREPACK") == "1";

    /// <summary>
    /// True when the L2 row blocking of GEMMs on prepacked f32 weights is disabled (<c>SHARPLIGHT_CPU_NO_GEMM_L2=1</c>): each task then
    /// runs one panel over all rows of its block, as before #74.
    /// </summary>
    public static readonly bool NoGemmL2Blocking = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_GEMM_L2") == "1";

    /// <summary>
    /// True when GEMMs on prepacked f32 weights never split K into chunks whose packed operand slices fit the last-level cache
    /// (<c>SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1</c>), as before #304.
    /// </summary>
    public static readonly bool NoGemmKChunk = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_GEMM_K_CHUNK") == "1";

    /// <summary>True when paired expert projections (gate and up of one layer, see <c>PairedMatMulId</c>) are disabled.</summary>
    public static readonly bool NoExpertPairs = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_PAIR") is "1" or "true";

    /// <summary>
    /// True when channels-last pooling keeps the direct window loop for every window (<c>SHARPLIGHT_CPU_NO_POOL_SEPARABLE=1</c>), as
    /// before #65, instead of the separable form for windows where it reads less.
    /// </summary>
    public static readonly bool NoPoolSeparable = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_POOL_SEPARABLE") == "1";

    /// <summary>
    /// True when the channels-last conv's tasks do not prefetch their next weight chunk into L2 (<c>SHARPLIGHT_CPU_NO_CONV_PREFETCH=1</c>),
    /// as before #289.
    /// </summary>
    public static readonly bool NoConvPrefetch = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_CONV_PREFETCH") == "1";

    /// <summary>
    /// True when Winograd convs split their tasks into one range per participant (<c>SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1</c>),
    /// as before #318, instead of one range per last-level cache.
    /// </summary>
    public static readonly bool NoWinogradCacheSplit = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT") == "1";

    /// <summary>
    /// The by-lane multiply-add micro-kernels of the tiled attention on the 128-bit tier (#303): <c>SHARPLIGHT_CPU_ATTENTION_LANE_FMA=0</c>
    /// keeps the broadcast form on NEON (as before #303); <c>=emulate</c> runs the lane kernels on x86 at <c>SHARPLIGHT_CPU_ISA=v128</c>
    /// (a shuffle per lane instead of <c>fmla v.4s, v.4s, v.s[i]</c>), to check their indexing without an Arm64 host.
    /// </summary>
    public static readonly string? AttentionLaneFma = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_ATTENTION_LANE_FMA");

    /// <summary>
    /// True when the tiled attention converts f16 K / V blocks in every task (<c>SHARPLIGHT_CPU_NO_ATTENTION_CONVERT=1</c>), as before
    /// #303, instead of converting the visible rows of a prompt pass to f32 once.
    /// </summary>
    public static readonly bool NoAttentionConvert = Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_NO_ATTENTION_CONVERT") == "1";

    /// <summary>
    /// Cross-step weight prefetch (<see cref="CpuWeightPrefetch"/>, #306), opt-in: <c>SHARPLIGHT_CPU_WEIGHT_PREFETCH=1</c> prefetches
    /// up to half the last-level cache ahead, <c>=&lt;n&gt;</c> (n &gt; 1) up to n KiB ahead; unset or 0 off. It measured no gain on a
    /// Zen 3 EPYC (docs/benchmarks.md §175).
    /// </summary>
    public static readonly long WeightPrefetchKiB = long.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_WEIGHT_PREFETCH"), out long kib) && kib > 0 ? kib : 0;

    /// <summary>Bytes the cross-step weight prefetch issues per claim of a parallel loop (<c>SHARPLIGHT_CPU_WEIGHT_PREFETCH_SLICE</c>, default 16 KiB).</summary>
    public static readonly int WeightPrefetchSlice = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_CPU_WEIGHT_PREFETCH_SLICE"), out int slice) && slice >= 64 ? slice : 16384;
}
