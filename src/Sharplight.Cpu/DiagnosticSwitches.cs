using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// Every <c>SHARPLIGHT_CPU_*</c> feature toggle (<see cref="Sharplight.Runtime.FeatureToggles"/>: options objects or environment variables) read by the CPU provider, read once per process. The defaults are the shipped
/// behavior. <c>SHARPLIGHT_CPU_ISA</c> is documented on <see cref="CpuIsa"/>.
/// <list type="bullet">
/// <item><c>SHARPLIGHT_CPU_THREADS=n</c>: degree of parallelism (default: processor count; performance cores on Arm64 big.LITTLE, <see cref="CpuParallel.DefaultThreads"/>) of CPU devices opened without <see cref="Runtime.DeviceOptions.Threads"/>.</item>
/// <item><c>SHARPLIGHT_CPU_SPIN_US=n</c>: microseconds a pool thread spins before sleeping.</item>
/// <item><c>SHARPLIGHT_CPU_PIN=core|cache</c>: pin pool worker i to one CPU / one last-level cache's CPUs (Linux / Android, performance cores first; <see cref="CpuAffinity"/>, off by default, #622).</item>
/// <item><c>SHARPLIGHT_CPU_HEAP_TRIM=0</c>: do not hand freed native memory back to the OS with glibc's <c>malloc_trim</c> after segments are disposed (<see cref="NativeHeapTrim"/>, #1632).</item>
/// <item><c>SHARPLIGHT_CPU_NO_FUSION=1</c>: disable elementwise fusion into producing ops.</item>
/// <item><c>SHARPLIGHT_CPU_DYNAMIC_INT8=0</c>: dynamically quantized products (ONNX DynamicQuantizeLinear → MatMulInteger, #1714) run as the decomposed f32 graph instead of <see cref="DynamicInt8MatMulOp"/>.</item>
/// <item><c>SHARPLIGHT_CPU_STATIC_INT8=0</c>: static int8 QDQ products (<c>MatMul(Clip(Round(x / s)), W.q8)</c> after Core <c>QuantizedProducts</c>, #1794) keep the separate Div / Round / Clip passes, the f32 codes' block requantization in <see cref="MatMulOp"/> and the separate output requantization, instead of <see cref="DynamicInt8MatMulOp"/>.</item>
/// <item><c>SHARPLIGHT_CPU_INT8_WHOLE_CHUNK=0</c>: <see cref="DynamicInt8MatMulOp"/>'s integer tile converts and scales its int32 sums every 32 values instead of once per 512-value K chunk (#1802).</item>
/// <item><c>SHARPLIGHT_CPU_SME_INT8=0</c> / <c>SHARPLIGHT_CPU_INT8_SME_SHARE=n</c> / <c>_MIN_ROWS=n</c> / <c>_CALLS=n</c>: the native SME int8 kernel of Apple M4+ (<see cref="SmeInt8"/>, <c>native/sharplight_cpu</c>, #1803) off; the percent of <see cref="DynamicInt8MatMulOp"/>'s columns it computes beside the <c>sdot</c> tiles (default 65, 0 = the Accelerate share instead), the rows from which it does (default 32) and its concurrent calls (default 1).</item>
/// <item><c>SHARPLIGHT_CPU_AMX=0</c> / <c>SHARPLIGHT_CPU_INT8_AMX_SHARE=n</c> / <c>_MIN_ROWS=n</c> / <c>_CALLS=n</c>: the native AMX int8 / bf16 kernels of Intel Xeon 4th gen+ on Linux (<see cref="AmxGemm"/>, <c>native/sharplight_cpu</c>, #2036) off; the percent of <see cref="DynamicInt8MatMulOp"/>'s columns on AMX (default 100, 0 = the integer tiles only), the rows from which it does (default 16) and its concurrent calls (default: every participant, split into column and row slices).</item>
/// <item><c>SHARPLIGHT_CPU_FAKE_QUANT=0</c>: a fake-quantization chain <c>[Mul(]Clip(Round(Div(x, s)))[, s)]</c> no product absorbs runs as its separate elementwise ops instead of one <see cref="FakeQuantOp"/> pass (#1794).</item>
/// <item><c>SHARPLIGHT_CPU_FAKE_QUANT_RECIPROCAL=1</c>: fake-quantizations (<see cref="FakeQuantOp"/>, conv epilogues) multiply by 1/s and divide only vectors with a lane near a rounding tie instead of always dividing by s (<see cref="FakeQuantKernel"/>, #1928; same values either way; off by default: slower than the division on Zen 5).</item>
/// <item><c>SHARPLIGHT_CPU_NATIVE_CLIP=0</c>: clips with the IEEE <c>Vector.Min</c> / <c>Max</c> instead of x86 <c>vminps</c> / <c>vmaxps</c> (or none for (-∞, +∞) bounds) where those are bit-identical (<see cref="VectorClip"/>): fake-quantization division loops (<see cref="FakeQuantKernel"/>, #1936), the channels-last conv micro-kernels' fused activation store (<see cref="ChannelsLastConvOp"/>), the unary Clip / HardSigmoid / HardSwish loops (#1939; A/B only, same values either way; replaces <c>SHARPLIGHT_CPU_FAKE_QUANT_NATIVE_CLIP</c>).</item>
/// <item><c>SHARPLIGHT_CPU_EPILOGUE_FAKE_QUANT=0</c>: conv epilogues do not absorb fake-quantization chains (<see cref="OutputEpilogue.Tail"/>, #1923); they run as <see cref="FakeQuantOp"/> passes.</item>
/// <item><c>SHARPLIGHT_CPU_NO_PREPACK=1</c>: do not keep a packed copy of static f32 matmul weights.</item>
/// <item><c>SHARPLIGHT_CPU_NO_GEMM_L2=1</c>: no L2 row blocking of GEMMs on prepacked f32 weights (one panel over all rows per task).</item>
/// <item><c>SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1</c>: GEMMs on prepacked f32 weights whose packed operands exceed the L3 budget run all of K in one pass (no K chunks).</item>
/// <item><c>SHARPLIGHT_CPU_ACCELERATE=0|1</c> / <c>SHARPLIGHT_CPU_ACCELERATE_SPLIT=n</c> / <c>SHARPLIGHT_CPU_ACCELERATE_MIN_ROWS=n</c>: matmul GEMMs on Apple's Accelerate (<see cref="AppleBlas"/>; default on macOS with SME, #1764) off / on for any macOS, the number of concurrent <c>cblas_sgemm</c> calls per product (default 2), and the rows from which f32 weights leave the NEON GEMM for Accelerate (default 32, <see cref="MatMulOp.AccelerateF32MinRows"/>).</item>
/// <item><c>SHARPLIGHT_CPU_ACCELERATE_BMM_MIN_ROWS=n</c> / <c>SHARPLIGHT_CPU_ACCELERATE_CONV_MIN_ROWS=n</c> / <c>SHARPLIGHT_CPU_ACCELERATE_MIN_WORK=n</c> / <c>SHARPLIGHT_CPU_ACCELERATE_CONV_BLOCK_KB=n</c>: the Accelerate paths of <see cref="BatchMatMulOp"/>, <see cref="ChannelsLastConvOp"/>, <see cref="ConvOp"/> and <see cref="Conv1dOp"/> (#1796): the fewest rows of a batched product (default 16), the fewest output pixels / positions of a conv (default 32), the K · outputs from which a conv takes Accelerate (default 8192, <see cref="AppleBlas.Pays"/>) and the operand bytes of one channels-last pipeline block (default 8192 KB).</item>
/// <item><c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION=0|1</c> / <c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION_MIN_ROWS=n</c> / <c>SHARPLIGHT_CPU_ACCELERATE_ATTENTION_CALLS=n</c>: prompt passes of the tiled attention on Apple's Accelerate (#1887, <c>AttentionOp.Accelerate.cs</c>; on where <see cref="AppleBlas.Enabled"/>): off / on, the query rows per sequence from which a pass takes it (default 128; packed spans: sequences that long must cover 3/4 of the rows) and the threads working through its (head, row block) tasks (default 0 = one per two tasks, at most every thread).</item>
/// <item><c>SHARPLIGHT_CPU_INT_GEMM_ACCELERATE_SHARE=n</c> / <c>_CALLS=n</c> / <c>_MIN_ROWS=n</c> / <c>_MEMORY_MB=n</c>: integer-GEMM products (Q8_0, Q4_0, ... from 64 rows) on Macs with Accelerate compute the first n % of their columns (default 40, 0 = off) as <c>cblas_sgemm</c> calls (default 1) on a decoded f32 copy beside the <c>sdot</c> tiles; the row threshold and the process-wide budget of those copies (default 1024 MB) (#1795, <c>MatMulOp.Hybrid.cs</c>).</item>
/// <item><c>SHARPLIGHT_CPU_ACCELERATE_INT=1</c>: integer-GEMM formats take the Accelerate f32 path instead of the integer GEMM (#1795 measurement; off by default).</item>
/// <item><c>SHARPLIGHT_CPU_GEMM_MIN_ROWS=n</c>: override the row thresholds from which matmul takes the GEMM path.</item>
/// <item><c>SHARPLIGHT_CPU_INT_DOT_MAX_ROWS=n</c>: most rows a matmul runs on the integer-dot rows before the float rows / GEMM (default: 4 on the WebAssembly pair-dot form, else unlimited; #2124).</item>
/// <item><c>SHARPLIGHT_CPU_NO_PAIR=1|true</c>: lower the gate and up expert projections of a layer separately instead of as one pair.</item>
/// <item><c>SHARPLIGHT_CPU_PROFILE=1|true|min</c>: per-op timing report (<c>min</c>: minimum per op instance).</item>
/// <item><c>SHARPLIGHT_CPU_NO_POOL_SEPARABLE=1</c>: channels-last pooling always runs the direct window loop (no separable row / column passes).</item>
/// <item><c>SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1</c>: channel concats copy every input (producers never write into the concat's buffer).</item>
/// <item><c>SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=1</c>: activation buffers of 16 MB and more are placed best fit like the others, not on the most recently released bytes (<see cref="CpuArenaPacker"/>).</item>
/// <item><c>SHARPLIGHT_CPU_NO_CONV_PREFETCH=1</c>: the channels-last conv does not prefetch the next weight chunk into L2 (it does for tasks that stream weights larger than L2).</item>
/// <item><c>SHARPLIGHT_CPU_WINOGRAD=auto|n|0</c>: from which batch (0: never) 3x3 stride-1 channels-last convs run by Winograd F(4x4, 3x3) (<see cref="WinogradConvOp.Policy"/>).</item>
/// <item><c>SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1</c> / <c>SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=n</c>: Winograd tasks in one range per participant instead of per last-level cache / a task scratch bound of n KiB instead of the tier's (#318, #333).</item>
/// <item><c>SHARPLIGHT_CPU_CODEBOOK_WARM=auto|1|0</c>: decode-sized AQLM products (<see cref="CodebookMatMulOp"/>) first read the codebooks once per last-level cache and split their rows per cache (auto: with more than two last-level caches, #530).</item>
/// <item><c>SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS=n</c>: rows from which AQLM products run the dense GEMM on decoded weight panels (0: never, #519).</item>
/// <item><c>SHARPLIGHT_TABLE_READ_AHEAD=0</c> / <c>SHARPLIGHT_TABLE_REQUEUE=0</c> / <c>SHARPLIGHT_TABLE_REQUEUE_ROUNDS=n</c> / <c>SHARPLIGHT_TABLE_READ_AHEAD_TRACE=1</c>:
/// read in <see cref="TableReadAhead"/> (the rows gathered from a large mapped table: read-ahead, queueing missing rows again before each gather, its rounds, a stderr trace; #472, #912).</item>
/// </list>
/// </summary>
internal static class DiagnosticSwitches
{
    /// <summary>Rows from which codebook products run the dense GEMM (<c>SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS</c>, 0: never), null: the tier's default.</summary>
    public static readonly int? CodebookGemmMinRows = FeatureToggles.ReadInt("SHARPLIGHT_CPU_CODEBOOK_GEMM_MIN_ROWS") is { } rows && rows >= 0 ? rows : null;

    /// <summary>
    /// Whether decode-sized codebook products warm every last-level cache with the codebooks and split their rows per cache
    /// (<c>SHARPLIGHT_CPU_CODEBOOK_WARM=1|0</c>; default: with more than two last-level caches, e.g. the eight CCDs of an EPYC 7663, #530).
    /// </summary>
    public static readonly bool CodebookWarm = FeatureToggles.ReadBool("SHARPLIGHT_CPU_CODEBOOK_WARM") ?? CpuTopology.LastLevelCaches > 2;

    /// <summary><c>SHARPLIGHT_CPU_PIN</c>: pool worker pinning (<see cref="CpuAffinity.Mode"/>); empty = off.</summary>
    public static readonly string CpuPin = FeatureToggles.Read("SHARPLIGHT_CPU_PIN") ?? "";

    /// <summary>True when freed native memory is not trimmed back to the OS (<c>SHARPLIGHT_CPU_HEAP_TRIM=0</c>, <see cref="NativeHeapTrim"/>).</summary>
    public static readonly bool NoHeapTrim = FeatureToggles.ReadBool("SHARPLIGHT_CPU_HEAP_TRIM") is false;

    /// <summary>True when elementwise fusion is disabled.</summary>
    public static readonly bool NoFusion = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_FUSION") is true;

    /// <summary>
    /// True when producers of channel-concat inputs always write buffers of their own (<c>SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE=1</c>),
    /// as before #291; the concat then copies every input.
    /// </summary>
    public static readonly bool NoConcatInPlace = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_CONCAT_IN_PLACE") is true;

    /// <summary>
    /// True when large activation buffers are placed best fit (<c>SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE=1</c>), as before #505, instead of on
    /// the most recently released bytes of the arena.
    /// </summary>
    public static readonly bool NoArenaRecentSpace = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_ARENA_RECENT_SPACE") is true;

    /// <summary>True when matmul weight prepacking is disabled.</summary>
    public static readonly bool NoPrepack = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_PREPACK") is true;

    /// <summary>
    /// True when the L2 row blocking of GEMMs on prepacked f32 weights is disabled (<c>SHARPLIGHT_CPU_NO_GEMM_L2=1</c>): each task then
    /// runs one panel over all rows of its block, as before #74.
    /// </summary>
    public static readonly bool NoGemmL2Blocking = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_GEMM_L2") is true;

    /// <summary>
    /// True when GEMMs on prepacked f32 weights never split K into chunks whose packed operand slices fit the last-level cache
    /// (<c>SHARPLIGHT_CPU_NO_GEMM_K_CHUNK=1</c>), as before #304.
    /// </summary>
    public static readonly bool NoGemmKChunk = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_GEMM_K_CHUNK") is true;

    /// <summary>True when paired expert projections (gate and up of one layer, see <c>PairedMatMulId</c>) are disabled.</summary>
    public static readonly bool NoExpertPairs = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_PAIR") is true;

    /// <summary>
    /// True when channels-last pooling keeps the direct window loop for every window (<c>SHARPLIGHT_CPU_NO_POOL_SEPARABLE=1</c>), as
    /// before #65, instead of the separable form for windows where it reads less.
    /// </summary>
    public static readonly bool NoPoolSeparable = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_POOL_SEPARABLE") is true;

    /// <summary>
    /// True when the channels-last conv's tasks do not prefetch their next weight chunk into L2 (<c>SHARPLIGHT_CPU_NO_CONV_PREFETCH=1</c>),
    /// as before #289.
    /// </summary>
    public static readonly bool NoConvPrefetch = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_CONV_PREFETCH") is true;

    /// <summary>
    /// True when Winograd convs split their tasks into one range per participant (<c>SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT=1</c>),
    /// as before #318, instead of one range per last-level cache.
    /// </summary>
    public static readonly bool NoWinogradCacheSplit = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_WINOGRAD_CACHE_SPLIT") is true;

    /// <summary>
    /// Bound of a Winograd task's scratch in KiB (<c>SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB=n</c>, n &gt; 0) instead of the built-in one,
    /// for task-size sweeps (#333); 0 = built-in.
    /// </summary>
    public static readonly int WinogradScratchKb =
        FeatureToggles.ReadInt("SHARPLIGHT_CPU_WINOGRAD_SCRATCH_KB") is { } kb && kb > 0 ? kb : 0;

    /// <summary>
    /// The by-lane multiply-add micro-kernels of the tiled attention on the 128-bit tier (#303): <c>SHARPLIGHT_CPU_ATTENTION_LANE_FMA=0</c>
    /// keeps the broadcast form on NEON (as before #303); <c>=emulate</c> runs the lane kernels on x86 at <c>SHARPLIGHT_CPU_ISA=v128</c>
    /// (a shuffle per lane instead of <c>fmla v.4s, v.4s, v.s[i]</c>), to check their indexing without an Arm64 host.
    /// </summary>
    public static readonly string? AttentionLaneFma = FeatureToggles.Read("SHARPLIGHT_CPU_ATTENTION_LANE_FMA");

    /// <summary>
    /// True when the tiled attention converts f16 K / V blocks in every task (<c>SHARPLIGHT_CPU_NO_ATTENTION_CONVERT=1</c>), as before
    /// #303, instead of converting the visible rows of a prompt pass to f32 once.
    /// </summary>
    public static readonly bool NoAttentionConvert = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_ATTENTION_CONVERT") is true;

    /// <summary>
    /// Lane groups per task of the tiled attention at 512 bits (<c>SHARPLIGHT_CPU_ATTENTION_LANE_GROUPS=1|2</c>: sixteen / up to thirty-two
    /// query rows; #331) instead of the choice by shape and thread count; 0 = that choice.
    /// </summary>
    public static readonly int AttentionLaneGroups = FeatureToggles.Read("SHARPLIGHT_CPU_ATTENTION_LANE_GROUPS") switch
    {
        "1" => 1,
        "2" => 2,
        _ => 0,
    };

    /// <summary>
    /// True when attention over packed sequences (i32 spans) and with DeBERTa's disentangled bias keeps the general per-(query, head)
    /// path (<c>SHARPLIGHT_CPU_NO_TILED_SPANS=1</c>), as before #275, instead of the tiled kernel.
    /// </summary>
    public static readonly bool NoTiledSpans = FeatureToggles.ReadBool("SHARPLIGHT_CPU_NO_TILED_SPANS") is true;

    /// <summary>
    /// True when decode-sized cached attention splits its tasks by KV head (<c>SHARPLIGHT_CPU_ATTENTION_BY_HEAD=1</c>), as before #369,
    /// instead of by key range over all KV heads (each task then reads its positions' K / V rows as one contiguous block).
    /// </summary>
    public static readonly bool AttentionByHead = FeatureToggles.ReadBool("SHARPLIGHT_CPU_ATTENTION_BY_HEAD") is true;

    /// <summary>Key-range tasks per thread of the by-position decode attention (<c>SHARPLIGHT_CPU_ATTENTION_SPLITS_PER_THREAD=n</c>, default 1: one contiguous range per thread; #369).</summary>
    public static readonly int AttentionSplitsPerThread =
        FeatureToggles.ReadInt("SHARPLIGHT_CPU_ATTENTION_SPLITS_PER_THREAD") is { } n && n > 0 ? n : 1;
}
