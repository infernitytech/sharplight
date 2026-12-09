using System.Collections.Frozen;
using System.Globalization;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// True when the int8 tensor-core GEMM (<c>mmq.slang</c>, <see cref="DeviceFeatures.MatrixInt8"/>) serves prefill-sized
    /// batches of a matmul with weights of <paramref name="type"/> and reduction length <paramref name="k"/>: q8_1-quantized
    /// activations, int8 MMAs per 32-value block. Without the feature the f16 tensor-core GEMM runs instead. Formats in
    /// <see cref="MmqLargeOnlyFormats"/> use it by default only for matmuls with <paramref name="n"/> and
    /// <paramref name="k"/> of at least <see cref="MmqLargeDimension"/> (smaller grids lose to the f16 GEMM's split-K).
    /// </summary>
    /// <remarks>
    /// Where the hand-written int8 MMA GEMM serves the format (<see cref="UseNativeMmq"/>, GeForce Ada) and <c>SHARPLIGHT_MMQ</c> is unset,
    /// the format takes the int8 GEMMs at every size. On CUDA LM heads (<see cref="NativeQ8DecodeHeadColumns"/> columns, K of at least
    /// <see cref="MmqHeadMinK"/>) take them too, whatever their K: their grid is never small (#1943, RTX 5090, Gemma 4 E4B's tied q8_0 head
    /// [2560 → 262144] at 64 rows 607 µs on split-K gemm_cm2 → 483 on gemm_mmq, step 9.11 → 9.00 ms; benchmarks/1943.md).
    /// </remarks>
    private bool UseMmq(DataType type, long n, long k)
        => _opt.Has(DeviceFeatures.MatrixInt8) && _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32
           && k % 32 == 0 && (MmqFormats.Contains(type) || NativeMmqByDefault(type, n, k)) && (type == ShaderTypes.Q8_0R || type == DataType.IQ4_NL || k % 256 == 0)
           && (!MmqLargeOnlyFormats.Contains(type) || NativeMmqByDefault(type, n, k) || (n >= MmqLargeDimension && k >= MmqLargeDimension)
               || (_opt.Target == ShaderTarget.Ptx && n >= NativeQ8DecodeHeadColumns && k >= MmqHeadMinK));

    /// <summary>Smallest K of an LM head that takes the int8 GEMM on CUDA although its format is large-only (<see cref="UseMmq"/>).</summary>
    private const long MmqHeadMinK = 2048;

    /// <summary>
    /// True when matmul <paramref name="n"/> multiplies int8 codes (<see cref="Graph.Optimization.QuantizedProducts.IsInt8"/>: x is
    /// <c>Clip(Round(·))</c> within [-128, 127]) by Q8_0 weights (<see cref="Graph.Optimization.QuantizedProducts"/>, static QDQ files, #1692)
    /// and the int8 GEMM can serve it, also where Q8_0 takes it only for large matmuls (<see cref="MmqLargeOnlyFormats"/>): the codes quantize
    /// exactly (unit block scales), where gemm_cm2 over the dequantized f16 tiles is slower. NVIDIA Vulkan on the RTX 4090, ViT-B/16 QDQ at
    /// batch 8 (1,576 rows): [768 → 3072] 106.5 µs (gemm_cm2, split K) vs 78.8 (gemm_mmq), [768 → 2304] 81.9 vs 57.3. <c>SHARPLIGHT_MMQ</c> keeps
    /// its say (an explicit format list or <c>0</c>).
    /// </summary>
    private bool IntegerProductMmq(Node n, MatMulPlan p) => IntegerProductMmq(n, p.W.Type, p.K);

    /// <summary><see cref="IntegerProductMmq(Node, MatMulPlan)"/> for weights of <paramref name="type"/> (the lowered type) and reduction length <paramref name="k"/>.</summary>
    private bool IntegerProductMmq(Node n, DataType type, long k)
        => DiagnosticSwitches.MmqFormats is null && type == ShaderTypes.Q8_0R && _opt.Has(DeviceFeatures.MatrixInt8) && _opt.Has(DeviceFeatures.SubgroupOps)
           && _opt.SubgroupSize == 32 && k % 32 == 0 && Sharplight.Graph.Optimization.QuantizedProducts.IsInt8(RootOf(n.Inputs[0]));

    /// <summary>
    /// True when the prompt-sized batches of matmul <paramref name="node"/> (weights of the lowered <paramref name="type"/>, [<paramref name="n"/>,
    /// <paramref name="k"/>]) run on the int8 GEMMs, as <see cref="LowerMatMul"/> decides it: <see cref="UseMmq"/>, or an integer product
    /// (<see cref="IntegerProductMmq(Node, DataType, long)"/>). The producers of x use it to predict which activation form the reader takes (#1702).
    /// </summary>
    private bool TakesInt8Gemm(Node node, DataType type, long n, long k)
        => UseMmq(type, n, k) || (QuantizedActivationsAllowed(node) && IntegerProductMmq(node, type, k));

    /// <summary>
    /// True when the format takes the int8 GEMMs at every size because the hand-written int8 MMA GEMM serves it (no <c>SHARPLIGHT_MMQ</c>
    /// list) for [<paramref name="n"/>, <paramref name="k"/>] weights; the large-only formats only where it is preferred
    /// (<see cref="NativeMmqPreferred"/>), and Q6_K elsewhere only from <see cref="NativeMmqMinColumnsFor"/> output columns.
    /// </summary>
    private bool NativeMmqByDefault(DataType type, long n, long k)
        => DiagnosticSwitches.MmqFormats is null && UseNativeMmq(type, k) && (NativeMmqPreferred || !MmqLargeOnlyFormats.Contains(type))
           && n >= NativeMmqMinColumnsFor(type);

    /// <summary>
    /// Formats of <see cref="MmqFormats"/> that take the int8 GEMM only for large matmuls (see <see cref="UseMmq"/>):
    /// <see cref="MatMulKernelOptions.Int8GemmLargeOnlyFormats"/> of the compilation, else <see cref="s_defaultMmqLargeOnlyFormats"/>.
    /// </summary>
    private IReadOnlySet<DataType> MmqLargeOnlyFormats
        => _mmqLargeOnlyFormats ??= Int8GemmFormats(_opt.Compile.MatMulKernels?.Int8GemmLargeOnlyFormats) ?? s_defaultMmqLargeOnlyFormats;

    private IReadOnlySet<DataType>? _mmqLargeOnlyFormats;

    /// <summary>Default large-only formats: Q8_0, none when <c>SHARPLIGHT_MMQ</c> names the formats.</summary>
    private static readonly FrozenSet<DataType> s_defaultMmqLargeOnlyFormats =
        DiagnosticSwitches.MmqFormats is null ? FrozenSet.Create(ShaderTypes.Q8_0R) : FrozenSet<DataType>.Empty;

    /// <summary>Smallest N and K at which the large-only formats take the int8 GEMM.</summary>
    private const long MmqLargeDimension = 4096;

    /// <summary>Weight formats the int8 GEMM can unpack (Q8_0 as its repacked form).</summary>
    public static IReadOnlySet<DataType> MmqSupportedFormats { get; } =
        FrozenSet.Create(ShaderTypes.Q8_0R, DataType.Q4_K, DataType.Q5_K, DataType.Q6_K, DataType.IQ4_NL, DataType.IQ4_XS, DataType.Q4Z_G32, ShaderTypes.Q4Z_G32C,
            DataType.Q4Z_G128);

    /// <summary>
    /// Weight formats whose prefill matmuls use the int8 GEMM (a subset of <see cref="MmqSupportedFormats"/>):
    /// <see cref="MatMulKernelOptions.Int8GemmFormats"/> of the compilation, else <see cref="s_defaultMmqFormats"/>.
    /// </summary>
    private IReadOnlySet<DataType> MmqFormats => _mmqFormats ??= Int8GemmFormats(_opt.Compile.MatMulKernels?.Int8GemmFormats) ?? s_defaultMmqFormats;

    private IReadOnlySet<DataType>? _mmqFormats;

    /// <summary>
    /// Default int8 GEMM formats: the formats where it beats the f16 tensor-core GEMM on the devices measured (see docs/benchmarks.md), or the
    /// list of the <c>SHARPLIGHT_MMQ</c> switch.
    /// </summary>
    private static readonly FrozenSet<DataType> s_defaultMmqFormats = DiagnosticSwitches.MmqFormats switch
    {
        null => FrozenSet.Create(ShaderTypes.Q8_0R, DataType.IQ4_NL, DataType.IQ4_XS),
        "0" => FrozenSet<DataType>.Empty,
        "all" => MmqSupportedFormats.ToFrozenSet(),
        var list => WithDeviceForms(list.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries)
            .Select(name => name == "q8_0" ? ShaderTypes.Q8_0R : DataType.Get(name))),
    };

    /// <summary>
    /// A format set of <see cref="MatMulKernelOptions"/> in the lowering's terms (Q8_0 as its repacked form, formats the int8 GEMM cannot unpack
    /// dropped), or null when the option is not set.
    /// </summary>
    private static FrozenSet<DataType>? Int8GemmFormats(IReadOnlySet<DataType>? formats)
        => formats is null ? null : WithDeviceForms(formats.Select(format => format == DataType.Q8_0 ? ShaderTypes.Q8_0R : format));

    /// <summary>The int8 GEMM's formats among <paramref name="formats"/>, Q4Z_G32 with its compact device form (<see cref="ShaderTypes.Q4Z_G32C"/>, #2344).</summary>
    private static FrozenSet<DataType> WithDeviceForms(IEnumerable<DataType> formats)
        => formats.SelectMany(format => format == DataType.Q4Z_G32 ? [format, ShaderTypes.Q4Z_G32C] : new[] { format }).Where(MmqSupportedFormats.Contains).ToFrozenSet();

    /// <summary>Activation rows from which the int8 GEMM serves a matmul (smaller batches stay on the matvecs and skinny f16 tiles).</summary>
    private static long MmqMinRows => DiagnosticSwitches.MmqMinRows ?? 33;

    /// <summary>
    /// Activation rows from which the int8 GEMMs serve a matmul with [<paramref name="n"/>, <paramref name="k"/>] weights of
    /// <paramref name="type"/>: <see cref="MmqMinRows"/>, or
    /// <see cref="NativeMmqMinRowsFor"/> for formats that take them only because the hand-written int8 MMA GEMM serves them
    /// (<see cref="NativeMmqByDefault"/>; smaller batches keep the K-quant decode GEMM, which is faster there), or
    /// <see cref="NativeQ8DecodeMinRows"/> where <see cref="NativeQ8Decode"/> holds.
    /// </summary>
    private long MmqMinRowsFor(DataType type, long n, long k)
        => DiagnosticSwitches.MmqMinRows is not null ? MmqMinRows
           : NativeQ8Decode(type, n, k) ? NativeQ8DecodeMinRows
           : !MmqFormats.Contains(type) && NativeMmqByDefault(type, n, k) ? NativeMmqMinRowsFor(type) : MmqMinRows;

    /// <summary>
    /// True when Q8_0 weights [<paramref name="n"/>, <paramref name="k"/>] take the hand-written int8 MMA GEMM from
    /// <see cref="NativeQ8DecodeMinRows"/> rows instead of <see cref="MmqMinRows"/> (#1689): where it is preferred (GeForce Ada) and serves
    /// the weights, for reductions of at least <see cref="NativeQ8DecodeMinK"/> values or outputs of at least
    /// <see cref="NativeQ8DecodeHeadColumns"/> columns (LM heads). Below 33 rows those matmuls took split-K gemm_cm2 (and gate / up as two
    /// launches instead of the fused dual form). RTX 4090, Qwen3-8B Q8_0 per layer at 24 rows: gate + up 2 x 114 → 137 µs (dual), down
    /// [12288 → 4096] 106 → 70, qkv 50 → 35, o 31 → 29; Qwen3-0.6B's head [1024 → 151936] 298 → 199 µs (benchmarks/1689.md). 16 rows lose
    /// on it (Qwen3-8B steps 11.0 → 11.5 ms) and keep the skinny GEMM. The bound is on K so that the members of a q / k / v group (one K)
    /// start at one row count and keep the multi-output form (<see cref="NativeMmqGroupWidths"/>), as gate / up keep the dual form.
    /// </summary>
    private bool NativeQ8Decode(DataType type, long n, long k)
        => type == ShaderTypes.Q8_0R && NativeMmqPreferred && (k >= NativeQ8DecodeMinK || n >= NativeQ8DecodeHeadColumns) && NativeMmqByDefault(type, n, k);

    /// <summary>First activation rows of the int8 GEMMs where <see cref="NativeQ8Decode"/> holds (above the skinny GEMM's 16).</summary>
    private const long NativeQ8DecodeMinRows = 17;

    /// <summary>
    /// Fewest K values for <see cref="NativeQ8Decode"/>: shorter reductions split K too little to fill the SMs with the 128-column tiles of
    /// narrow products, where split-K gemm_cm2 wins (Qwen3-0.6B Q8_0 at 24 rows: [3072 → 1024] 13.3 µs vs 9.2 + reduce,
    /// [2048 → 1024] 11.3 vs 7.2 + reduce; steps +1.5-2 % with every matmul on it).
    /// </summary>
    private const long NativeQ8DecodeMinK = 4096;

    /// <summary>Fewest output columns for which <see cref="NativeQ8Decode"/> holds at any K (LM heads; no q / k / v member is this wide).</summary>
    private const long NativeQ8DecodeHeadColumns = 32768;

    /// <summary>
    /// Activation rows from which the fp8 GEMM serves a matmul: from 17 rows (above the skinny GEMM) its E4M3 operands read the
    /// weights at about the 1-row matvec's speed, ahead of gemm_cm2 on f16-decoded weights (Blackwell, FP8 [5120→17408] at
    /// 64 rows: 80 vs 116 µs). Weights [<paramref name="n"/>, <paramref name="k"/>] that the hand-written FP8 GEMM's decode form takes
    /// (<see cref="UseNativeFp8Gemm"/>) start at <see cref="NativeFp8DecodeMinRows"/> rows: its 32-row token tiles beat the skinny
    /// GEMM at 9-16 rows (Qwen3-8B-FP8 decode steps, RTX PRO 4500: 12 sequences 13.06-13.18 → 12.44-12.52 GPU ms, 16: 13.53-13.69 →
    /// 12.91-12.95; 8 unchanged), with the activations quantized to E4M3 as from 17 rows.
    /// </summary>
    private long Fp8GemmMinRows(DataType type, long n, long k)
        => BatchInvariantFp8(type, n, k) ? 1 : DiagnosticSwitches.Fp8GemmMinRows ?? (NativeFp8DecodeColumns != NativeFp8Tile && UseNativeFp8Gemm(type, n, k) ? NativeFp8DecodeMinRows : 17);

    /// <summary>First row count served by the 8-bit GEMM of <paramref name="p"/> with activations encoded as <paramref name="code"/>.</summary>
    private long QuantizedGemmMinRows(MatMulPlan p, ActivationCode code) => code == ActivationCode.Fp8 ? Fp8GemmMinRows(p.W.Type, p.N, p.K) : MmqMinRowsFor(p.W.Type, p.N, p.K);

    /// <summary>
    /// K values staged per step of the int8 GEMM: the largest of 128, 64 and 32 dividing K (longer steps amortize the
    /// staging barriers). Q6_K stages a second copy of its codes and stays at 64 to fit the 48 KiB of shared memory.
    /// </summary>
    private static int MmqBlockK(DataType type, long k)
    {
        int preferred = DiagnosticSwitches.MmqBlockK ?? (type == DataType.Q6_K ? 64 : 128);
        for (int bk = preferred; bk > 32; bk /= 2)
        {
            if (k % bk == 0)
            {
                return bk;
            }
        }

        return 32;
    }

    /// <summary>
    /// Warp layout (warps M, warps N, fragments M, fragments N) of the int8 GEMM for a tile of <paramref name="tileRows"/>
    /// tokens: 128-token tiles use 2x4 subgroups with 4x2 fragments, 64-token tiles 2x4 with 2x2. The integer form (<paramref name="integer"/>,
    /// #1704) takes tiles of 64 columns: 128 x 64 as 4x2 subgroups with 2x2 fragments, 64 x 64 as 2x2 with 2x2 (with no block scaling its
    /// time goes to the stores, and narrower tiles give more workgroups; RTX 4090, ViT-B/16 QDQ GPU ms at batch 1 / 2 / 8 / 32 with the
    /// 128-row form everywhere 0.884 / 1.203 / 2.70 / 10.78 vs 0.915 / 1.243 / 2.79 / 11.31 on the default layouts, benchmarks/1704.md).
    /// </summary>
    private static int[] MmqLayout(int tileRows, bool integer = false) => tileRows switch
    {
        64 => DiagnosticSwitches.MmqLayout64 ?? (integer ? [2, 2, 2, 2] : [2, 4, 2, 2]),
        _ => DiagnosticSwitches.MmqLayout ?? (integer ? [4, 2, 2, 2] : [2, 4, 4, 2]),
    };

    /// <summary>
    /// Token rows of the int8 / fp8 GEMM tile for a batch of <paramref name="rows"/> rows of [<paramref name="n"/>, <paramref name="k"/>]
    /// weights staged <paramref name="blockK"/> K values per step: 64 up to 64 rows, else 128, but for the int8 GEMM's short reductions
    /// (K up to <see cref="MmqShortTileMaxK"/>) the height of the lower <see cref="MmqTileCost"/> (128 on a tie, #1739): grids of a
    /// static int8 QDQ encoder's GEMMs at batch 1 are a few dozen 128-row tiles on 128-188 compute units, and a short tile's time is
    /// mostly fixed cost. With <c>SHARPLIGHT_FP8_SHORT_TILES=1</c> (opt-in) the fp8 GEMM also takes 64-row tiles up to
    /// <see cref="Fp8ShortTileMaxRows"/> rows where they pad fewer rows than 128-row tiles (rows mod 128 in 1-64), which also leaves grids
    /// large enough to need no K split. RTX PRO 4500, Qwen3-8B-FP8 BatchBench steps of 64 decode rows plus a prompt chunk, GPU ms: 150 / 171 /
    /// 300 rows 31.1 / 31.7 / 42.0 → 27.0 / 27.7 / 36.8 (104 / 128 rows: 128-row tiles faster); serving at 16 / 64 streams moved by +4 % /
    /// +1 %, within the session spread, and greedy outputs of 129-384-token prompts round differently, so it is not the default
    /// (benchmarks section 47). <c>SHARPLIGHT_MMQ_SHORT_MAX_ROWS=n</c>: 64-row tiles exactly up to n rows. The integer form
    /// (<paramref name="integer"/>, #1704) takes 64-row tiles up to 64 rows and 128-row tiles above (the cost model is fitted to the scaled form).
    /// </summary>
    private int MmqTileRowsFor(long rows, long n, long k, int blockK, bool fp8 = false, bool integer = false)
    {
        if (DiagnosticSwitches.MmqShortTileMaxRows is { } forced)
        {
            return rows <= forced ? 64 : 128;
        }

        if (rows <= 64 || (fp8 && DiagnosticSwitches.Fp8ShortTiles && rows <= Fp8ShortTileMaxRows && (rows - 1) % 128 < 64))
        {
            return 64;
        }

        return !fp8 && !integer && k <= MmqShortTileMaxK && DiagnosticSwitches.MmqTileCost
            && MmqTileCost(64, rows, n, k, blockK) < MmqTileCost(128, rows, n, k, blockK) ? 64 : 128;
    }

    /// <summary>
    /// Longest reduction for which <see cref="MmqTileRowsFor"/> weighs 64-row tiles above 64 rows: the encoder shapes
    /// <see cref="MmqTileCost"/> is fitted to (K 768 and 1,024). Longer reductions (LLM prompt GEMMs) keep 128-row tiles, unmeasured against 64.
    /// </summary>
    private const long MmqShortTileMaxK = 1024;

    /// <summary>
    /// Modelled time (µs, RTX 4090 Vulkan) of the int8 GEMM (<c>gemm_mmq</c>) on <paramref name="tileRows"/>-row tiles for
    /// <paramref name="rows"/> rows of [<paramref name="n"/>, <paramref name="k"/>] weights: waves of one workgroup per compute unit
    /// (<see cref="GemmWaveTiles"/>, with the grid's K split from <see cref="ChooseSplit"/>) times a workgroup's time, 15 µs plus 1 µs per
    /// 128 K values of its slice on 128-row tiles, 2 + 1.75 µs on 64-row tiles (the split partials' reduction is a launch of its own and not
    /// counted). Fitted to the static int8 QDQ encoders' GEMMs (#1739; ViT-B/16, K = 768, and DINOv2-L, K = 1,024, at batch 1-32;
    /// OnnxBench --profile launch minima with <c>SHARPLIGHT_MMQ_SHORT_MAX_ROWS</c> 0 vs 100000): every one of 33 shapes picks the faster
    /// height or a tie, e.g. ViT-B/16 [768 → 768] / [768 → 2304] / [768 → 3072] at 197 rows 18.4 / 18.4 / 19.5 vs 12.1 / 13.3 / 15.4 µs on
    /// 128- vs 64-row tiles, at 591 rows 18.4 / 25.6 / 26.6 vs 13.3 / 28.7 / 31.7; DINOv2-L [1024 → 3072] at 2,056 rows 132 (split 2) vs
    /// 106.5 (unsplit), [1024 → 4096] at 771 rows 60.4 vs 70.7, at 8,224 rows 438 vs 506 (full table in docs/benchmarks/1739.md).
    /// </summary>
    private double MmqTileCost(int tileRows, long rows, long n, long k, int blockK)
    {
        long wave = Math.Max(1, GemmWaveTiles);
        long tiles = Grid.Div(n, MmqColumns(tileRows)) * Grid.Div(rows, tileRows);
        int split = ChooseSplit(n, k, rows, tileRows, MmqColumns(tileRows), blockK, wave);
        double steps = Grid.Div(Grid.Div(k, 128), split);
        double workgroup = tileRows == 64 ? 2 + 1.75 * steps : 15 + steps;
        return Grid.Div(tiles * split, wave) * workgroup;
    }

    /// <summary>Rows up to which the fp8 GEMM may take 64-row tiles above 64 rows (see <see cref="MmqTileRowsFor"/>).</summary>
    private const long Fp8ShortTileMaxRows = 384;

    private static int MmqColumns(int tileRows, bool integer = false)
    {
        var layout = MmqLayout(tileRows, integer);
        return layout[1] * layout[3] * 16;
    }

    /// <remarks>
    /// <paramref name="integer"/>: the integer form (<c>MQ_INTEGER</c>, <see cref="MmqIntegerProduct"/>); <paramref name="yAligned"/>: the
    /// tensor the launch writes (dense rows of N, or the split partials' scratch) starts 8-byte aligned, so even N stores column pairs as one
    /// 8-byte store (<c>MQ_Y_PAIRS</c>; the partials' [SPLITK][T][N] slices then start aligned too).
    /// </remarks>
    private Dictionary<string, string> MmqMacros(DataType type, long n, long k, int tileRows, int split, bool integer = false, bool yAligned = false)
    {
        var layout = MmqLayout(tileRows, integer);
        if (layout[0] * layout[2] * 16 != tileRows)
        {
            throw new NotSupportedException($"int8 GEMM layout {string.Join(',', layout)} does not give {tileRows}-token tiles.");
        }

        var macros = Macros(("WFMT", WeightFormat(type)!.Value), ("K", k), ("N", n), ("Y_STRIDE", n), ("ROW_BYTES", type.ByteSize(k) + "ull"),
            ("MQ_WM", layout[0]), ("MQ_WN", layout[1]), ("MQ_FM", layout[2]), ("MQ_FN", layout[3]), ("MQ_BK", MmqBlockK(type, k)),
            ("SPLITK", split), ("MQ_GENERIC_LAYOUT", DiagnosticSwitches.MmqGenericLayout), ("MQ_INTEGER", integer ? 1 : 0),
            ("MQ_Y_PAIRS", yAligned && DiagnosticSwitches.MmqStorePairs && n % 2 == 0 ? 1 : 0));
        AddTileGroup(macros);
        return macros;
    }

    /// <summary>
    /// K split of an 8-bit GEMM (int8 or fp8) staging <paramref name="blockK"/> values per step for <paramref name="rows"/>
    /// activation rows (grids too small to fill the GPU).
    /// </summary>
    private int QuantizedGemmSplit(long n, long k, long rows, int blockK, bool fp8 = false, bool integer = false)
    {
        int tileRows = MmqTileRowsFor(rows, n, k, blockK, fp8, integer);
        return ChooseSplit(n, k, rows, tileRows, MmqColumns(tileRows, integer), blockK, GemmWaveTiles);
    }

    /// <summary>
    /// Emits the activation quantization and the int8 GEMM launches (plus split-K reduction) of a planned matmul for
    /// batches of at least <see cref="MmqMinRows"/> rows. The caller keeps its f16 GEMM launches off that range.
    /// </summary>
    /// <remarks>
    /// From <see cref="NativeMmqMinRowsFor"/> rows the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c>) serves the matmul where
    /// <see cref="UseNativeMmq"/> holds.
    /// </remarks>
    /// <remarks>
    /// With <paramref name="epilogue"/> (the group after the product), the hand-written GEMM applies it in its store where
    /// <see cref="NativeMmqEpilogueSource"/> gives a CUDA form, the Slang GEMM for integer products (<see cref="MmqIntegerProduct"/>) where
    /// <see cref="MmqEpilogueSource"/> gives one, in its store without a K split (#1704) and in the split-K reduction (#1746); the returned
    /// condition holds for the batches whose group a store applies (null: none). A product sliced into column members
    /// (<see cref="LoweringUnit.SlicedEpilogues"/>) stores the members' groups too, whose own launches then run only for the other batches.
    /// </remarks>
    private Func<Bindings, bool>? EmitMmq(MatMulPlan p, MatMulEpilogue? epilogue = null)
    {
        Func<Bindings, bool>? served = null;
        var condition = _launchCondition;
        bool integer = MmqIntegerProduct(p);
        // #2102: on CUDA also for block-scaled products (the group of a matmul folded for the hand-written GEMM's store,
        // NativeMmqEpilogueWeights): the Slang GEMM serves the rows below that GEMM's, e.g. a Q8_0 LM head at 33-127 decode rows on
        // Blackwell, whose soft cap (Gemma) was a launch of its own over the [rows, vocab] logits (62 µs at 64 rows on the RTX 5090).
        var store = epilogue is not null && (integer || (_compiler.CompilesCuda(_opt.Target) && DiagnosticSwitches.MmqCudaEpilogue))
            ? MmqEpilogueSource(p, epilogue) : null;
        // The unsplit launches of the Slang GEMM apply the store (no hand-written GEMM on such targets): the steps the split rows of #1747 serve.
        int blockK = MmqBlockK(p.W.Type, p.K);
        long minRows = QuantizedGemmMinRows(p, ActivationCode.Q8_1);
        var ySplit = store is null || UseNativeMmq(p.W.Type, p.K) ? null
            : PlanMmqSplitStore(p, store, epilogue!.Output, integer,
                rows => rows >= minRows && QuantizedGemmSplit(p.N, p.K, rows, blockK, integer: integer) == 1, p.X.Shape[0] * p.RowsPerLead,
                tileRows => MmqMacros(p.W.Type, p.N, p.K, tileRows, 1, integer, true));
        var storeServed = EmitQuantizedGemm(p, "mmq", ActivationCode.Q8_1, MmqBlockK(p.W.Type, p.K),
            (tileRows, split) => split == 1 && store is not null
                ? MmqEpilogueKernel(store, MmqMacros(p.W.Type, p.N, p.K, tileRows, split, integer, store.Outputs.All(o => o.ByteOffset % 8 == 0)))
                : Lib("mmq.slang", "gemm_mmq", MmqMacros(p.W.Type, p.N, p.K, tileRows, split, integer, split > 1 || p.Y.ByteOffset % 8 == 0)),
            nativeEmit: UseNativeMmq(p.W.Type, p.K)
                ? (quantized, min, max) =>
                {
                    if (!NativeMmqAligned(p.W, quantized))
                    {
                        return false;
                    }

                    var code = epilogue is null ? null : NativeMmqEpilogueSource(p, epilogue);
                    EmitNativeMmq(p, quantized, min, max, code);
                    if (code is not null)
                    {
                        Func<Bindings, bool> nativeServed = b => (condition?.Invoke(b) ?? true) && p.RowCount(b) >= min && p.RowCount(b) <= max;
                        served = nativeServed;
                        foreach (var member in code.MemberUnits ?? [])
                        {
                            // The column members' groups run for the other batches (#1710).
                            var s = nativeServed;
                            _halvesServed[member] = _halvesServed.TryGetValue(member, out var earlier) ? b => earlier(b) || s(b) : s;
                            if (_slicedMemberCopies.TryGetValue(member, out var kvCopy) && !code.HalfCopies.Contains(kvCopy))
                            {
                                // The f16 K / V copy the Slang GEMM's store plans (#1940), which the hand-written GEMM's store does not
                                // write (SHARPLIGHT_NATIVE_MMQ_KV_F16=0; else MQN_YSPLIT_H, #2429): its group (which converts the f32 rows)
                                // does not run here, so convert after the GEMM (#2401).
                                EmitKvHalfConversion(kvCopy, member.Fused!, b => p.RowCount(b) >= min && p.RowCount(b) <= max);
                            }
                        }
                    }

                    return true;
                }
                : null,
            nativeMinRows: UseNativeMmq(p.W.Type, p.K) ? NativeMmqMinRowsFor(p.W.Type) : null, store: store, integer: integer, ySplit: ySplit,
            halfOnlyKernel: store is { HalfCopies.Length: > 0 }
                ? tileRows => MmqEpilogueKernel(store, MmqMacros(p.W.Type, p.N, p.K, tileRows, 1, integer, store.Outputs.All(o => o.ByteOffset % 8 == 0)), halfOnly: true)
                : null);
        if (storeServed is not null)
        {
            var native = served;
            served = native is null ? storeServed : b => native(b) || storeServed(b);
            foreach (var member in store!.MemberUnits ?? [])
            {
                // The column members' groups run for the other batches (#1746).
                var s = storeServed;
                _halvesServed[member] = _halvesServed.TryGetValue(member, out var earlier) ? b => earlier(b) || s(b) : s;
            }
        }

        return served;
    }

    /// <summary>
    /// The row counts the int8 GEMMs probe for their K splits from <paramref name="minRows"/> to <paramref name="splitMax"/>: every multiple
    /// of 64 and the largest, which visits the largest row count of every tile count of both tile heights.
    /// </summary>
    private static IEnumerable<long> SplitProbes(long minRows, long splitMax)
    {
        for (long rows = minRows; rows <= splitMax; rows = rows == splitMax ? splitMax + 1 : Math.Min(splitMax, (rows / 64 + 1) * 64))
        {
            yield return rows;
        }
    }

    /// <summary>
    /// Emits an 8-bit tensor-core GEMM (activations quantized to <paramref name="code"/>, 64- or 128-token tiles of the
    /// <see cref="MmqLayout"/> layouts, <paramref name="blockK"/> K values per staged step) with its split-K variants and
    /// reduction for batches of at least <see cref="QuantizedGemmMinRows"/> rows. <paramref name="kernel"/> compiles the GEMM for a
    /// tile height and a K split; <paramref name="tokenTilesFirst"/> when it reads grid x as the token tile (see gemm_fp8);
    /// <paramref name="native"/> gives the launch variants of the hand-written provider GEMM for the quantized activations and a
    /// row range from <see cref="NativeGemmMinRows"/> (same arguments), or null. <paramref name="fusedKernel"/>, when given, compiles the
    /// split-K form that reduces in the last workgroup of each tile (splitk.slang, SPLITK_FUSED), which then replaces the partial
    /// launch and the reduction. <paramref name="nativeEmit"/>, when given instead of <paramref name="native"/>, emits a hand-written GEMM
    /// with launch arguments of its own for the quantized activations and the same row range, returning false when it does not apply.
    /// <paramref name="store"/>: the store epilogue <paramref name="kernel"/> compiles in for K split 1 (#1704; not with <paramref name="native"/>
    /// variants, which share the launch's arguments); the unsplit launch then writes the group's output (or the column members' outputs) with
    /// the epilogue's arguments, the split-K reduction too unless <c>SHARPLIGHT_MMQ_REDUCE_EPILOGUE=0</c> (#1746; not with
    /// <paramref name="fusedKernel"/>), and the returned condition holds for the batches they serve (null without <paramref name="store"/> or
    /// when the GEMM serves no batch). <paramref name="halfOnlyKernel"/>: with f16 K / V copies of <paramref name="store"/>'s column members
    /// (<see cref="SlicedMemberKvHalfCopy"/>, #1940), the unsplit store for a tile height that skips their f32 rows (<see cref="MmqEpilogueCode.HalfOnly"/>).
    /// </summary>
    private Func<Bindings, bool>? EmitQuantizedGemm(MatMulPlan p, string name, ActivationCode code, int blockK, Func<int, int, CompiledKernel> kernel,
        bool tokenTilesFirst = false, Func<TensorRef, long, long, KernelVariant[]?>? native = null, Func<int, int, CompiledKernel>? fusedKernel = null,
        long? nativeMinRows = null, Func<TensorRef, long, long, bool>? nativeEmit = null, MmqEpilogueCode? store = null, bool integer = false,
        MmqSplitStore? ySplit = null, Func<int, CompiledKernel>? halfOnlyKernel = null)
    {
        if (store is not null && native is not null)
        {
            throw new ArgumentException("A store epilogue of the quantized GEMM cannot share its launch with native variants.", nameof(store));
        }


        long n = p.N;
        long k = p.K;
        // Grid of a kernel indexing (token tile, weight tile) as (x, y) when tokenTilesFirst, else (y, x).
        Grid TileGrid(long rows, int tileRows, int columns, uint z = 1) => tokenTilesFirst
            ? new Grid(Grid.Div(rows, tileRows), Grid.Div(n, columns), z)
            : new Grid(Grid.Div(n, columns), Grid.Div(rows, tileRows), z);
        long rowsMax = p.X.Shape[0] * p.RowsPerLead;
        long minRows = QuantizedGemmMinRows(p, code);
        if (rowsMax < minRows)
        {
            return null;
        }

        string label = MatMulLabel(p);
        var quantized = QuantizedActivations(label, [p.Node], p.Node.Inputs[0], p.X, p.XStride, p.RowsPerLead, k, minRows, rowsMax, code);
        long nativeMin = Math.Max(minRows, nativeMinRows ?? NativeGemmMinRows);
        var nativeVariants = rowsMax >= nativeMin ? native?.Invoke(quantized, nativeMin, rowsMax) : null;
        if (nativeVariants is null && !(rowsMax >= nativeMin && nativeEmit is not null && nativeEmit(quantized, nativeMin, rowsMax)))
        {
            nativeMin = long.MaxValue;
        }

        bool InRange(Bindings b) => p.RowCount(b) >= minRows && p.RowCount(b) < nativeMin;
        bool fp8 = code == ActivationCode.Fp8;
        int Split(Bindings b) => QuantizedGemmSplit(n, k, p.RowCount(b), blockK, fp8, integer);
        int TileRows(long rows) => MmqTileRowsFor(rows, n, k, blockK, fp8, integer);
        int Columns(int tileRows) => MmqColumns(tileRows, integer);

        var direct = new List<KernelVariant>();
        if (nativeVariants is not null)
        {
            direct.AddRange(nativeVariants);
        }

        // The row counts below the hand-written GEMM's a batch can have (#1742; null: all of them). None where it serves every row count
        // from minRows (Q8_0R on Ada), or where the rows per lead put every batch above (a ViT's 197 tokens per image).
        long splitMax = Math.Min(rowsMax, nativeMin - 1);
        var ownRows = RowCountsIn(p.X, p.RowsPerLead, minRows, splitMax);
        foreach (int tileRows in new[] { 64, 128 })
        {
            if (minRows > splitMax || ownRows is not null
                && !ownRows.Any(rows => TileRows(rows) == tileRows && QuantizedGemmSplit(n, k, rows, blockK, fp8, integer) == 1))
            {
                continue;
            }

            int columns = Columns(tileRows);
            bool Unsplit(Bindings b) => InRange(b) && TileRows(p.RowCount(b)) == tileRows && Split(b) == 1;
            Grid UnsplitGrid(Bindings b) => TileGrid(p.RowCount(b), tileRows, columns);
            if (ySplit is null && store is { HalfCopies.Length: > 0 })
            {
                // The f16 K / V copies of column members (#1940): f32 rows too, or without them once every reader took the copies.
                direct.Add(new KernelVariant(b => Unsplit(b) && !store.HalfOnly, kernel(tileRows, 1), UnsplitGrid));
                direct.Add(new KernelVariant(b => Unsplit(b) && store.HalfOnly, halfOnlyKernel!(tileRows), UnsplitGrid));
                continue;
            }

            if (ySplit is null)
            {
                direct.Add(new KernelVariant(Unsplit, kernel(tileRows, 1), UnsplitGrid));
                continue;
            }

            // The store's forms (#1747): f32 rows only, f32 and split rows, split rows only.
            direct.Add(new KernelVariant(b => Unsplit(b) && !ySplit.Stores(p.RowCount(b)), ySplit.Kernel(tileRows, 0), UnsplitGrid));
            direct.Add(new KernelVariant(b => Unsplit(b) && ySplit.Stores(p.RowCount(b)) && p.RowCount(b) < ySplit.SkipFrom(), ySplit.Kernel(tileRows, 1), UnsplitGrid));
            direct.Add(new KernelVariant(b => Unsplit(b) && ySplit.Stores(p.RowCount(b)) && p.RowCount(b) >= ySplit.SkipFrom(), ySplit.Kernel(tileRows, 2), UnsplitGrid));
        }

        TensorRef[] directY = store?.Writes ?? [p.Y];
        Func<Bindings, bool>? storeServed = null;
        if (direct.Count > 0)
        {
            KernelArg[] ys = ySplit is null ? [] : [Pointer(ySplit.Copy)];
            Emit($"{label} {name}{store?.Label}{(ySplit is null ? "" : " →block-split")}", [p.Node, .. store?.Group ?? []], direct,
                [Pointer(quantized), Pointer(p.W), .. directY.Select(y => (KernelArg)Pointer(y)), .. store?.Args.Select(a => (KernelArg)Pointer(a)) ?? [], .. ys,
                    TokenArg(p.X, p.RowsPerLead), .. store?.Scalars ?? []],
                [quantized, p.W, .. store?.Args ?? []], ySplit is null ? directY : [.. directY, ySplit.Copy]);
            var outerCondition = _launchCondition;
            storeServed = store is null ? null : b => (outerCondition?.Invoke(b) ?? true) && InRange(b) && Split(b) == 1;
        }

        // Split-K: the same tiles summing K ranges into partials, then the reduction of matmul.slang.
        var tiledSplits = new SortedSet<(int TileRows, int Split)>();
        long scratchBytes = 0;
        // The split depends on the rows through the tile height and count: probing every multiple of 64 rows (and the largest
        // row count) visits the largest row count of every tile count of both heights; where only some row counts occur, those.
        IEnumerable<long> probes = ownRows ?? SplitProbes(minRows, splitMax);
        foreach (long rows in probes)
        {
            int split = QuantizedGemmSplit(n, k, rows, blockK, fp8, integer);
            if (split > 1)
            {
                tiledSplits.Add((TileRows(rows), split));
                scratchBytes = Math.Max(scratchBytes, split * rows * n * 4);
            }
        }

        if (tiledSplits.Count == 0)
        {
            return storeServed;
        }

        var partial = SplitScratch(scratchBytes);
        var condition = _launchCondition;
        var notMulti = fp8
            ? NoteMultiGemmPart(p.Node, new MultiGemmPart(true, quantized, p.W, p.Y, null, p.Macros,
                b => (condition?.Invoke(b) ?? true) && InRange(b) && Split(b) > 1, p.RowCount, rowsMax, TokenArg(p.X, p.RowsPerLead)))
            : _ => true;
        if (fusedKernel is not null && DiagnosticSwitches.SplitKFused)
        {
            long tiles = tiledSplits.Max(ts => Grid.Div(n, Columns(ts.TileRows)) * Grid.Div(splitMax, ts.TileRows));
            var arrivals = SplitArrivals(tiles);
            var fusedVariants = tiledSplits.Select(ts => new KernelVariant(
                b => InRange(b) && TileRows(p.RowCount(b)) == ts.TileRows && Split(b) == ts.Split && notMulti(b),
                fusedKernel(ts.TileRows, ts.Split),
                b => TileGrid(p.RowCount(b), ts.TileRows, Columns(ts.TileRows), (uint)ts.Split)));
            Emit($"{label} {name} split-k", [p.Node], [.. fusedVariants],
                [Pointer(quantized), Pointer(p.W), Pointer(partial), Pointer(p.Y), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
                [quantized, p.W], [partial, p.Y, arrivals]);
            return storeServed;
        }

        var partialVariants = tiledSplits.Select(ts => new KernelVariant(
            b => InRange(b) && TileRows(p.RowCount(b)) == ts.TileRows && Split(b) == ts.Split && notMulti(b),
            kernel(ts.TileRows, ts.Split),
            b => TileGrid(p.RowCount(b), ts.TileRows, Columns(ts.TileRows), (uint)ts.Split)));
        Emit($"{label} {name} split-k", [p.Node], [.. partialVariants],
            [Pointer(quantized), Pointer(p.W), Pointer(partial), TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W], [partial]);

        // #1746: the reduction applies the store epilogue (DINOv2-L's int8 products at batch 1 split K).
        var reduceStore = DiagnosticSwitches.MmqReduceEpilogue ? store : null;
        // With f16 K / V copies of column members (#1940) a half-only form beside it once every reader took the copies.
        bool[] halfOnlyForms = reduceStore is { HalfCopies.Length: > 0 } ? [false, true] : [false];
        // #1837: the f16 operand rows of a tensor-operation RelativeAttention (k / v of a conformer; Y_HALF 2: their f32 rows not).
        var relativeValue = reduceStore is null ? p.Node.Output
            : reduceStore is { Members: null, HalfCopies.Length: 0 } ? reduceStore.Group.Select(g => g.Output).FirstOrDefault(v => _refs.TryGetValue(v, out var r) && r == reduceStore.Output)
            : null;
        var relative = relativeValue is null ? null : SplitReduceRelativeOperand(p, relativeValue, reduceStore?.Output ?? p.Y);
        if (relative is { } served)
        {
            var relativeCondition = _launchCondition;
            served.Operand.Served.Add(b => (relativeCondition?.Invoke(b) ?? true) && InRange(b) && Split(b) > 1 && notMulti(b));
        }

        var reduceVariants = tiledSplits.Select(ts => ts.Split).Distinct().SelectMany(split => halfOnlyForms.Select(halfOnly =>
        {
            var macros = new Dictionary<string, string>(p.Macros) { ["SPLITK"] = split.ToString(CultureInfo.InvariantCulture) };
            if (relative is { } rel)
            {
                macros = rel.Copy.With(macros, 2);
            }

            return new KernelVariant(
                b => InRange(b) && Split(b) == split && notMulti(b) && (halfOnlyForms.Length == 1 || reduceStore!.HalfOnly == halfOnly),
                reduceStore is null ? Lib("matmul.slang", "splitk_reduce", macros) : MmqReduceEpilogueKernel(reduceStore, macros, halfOnly),
                b => new Grid(Grid.Div(p.RowCount(b) * n, 256)));
        }));
        TensorRef[] reducedY = reduceStore?.Writes ?? [p.Y];
        KernelArg[] relativeArgs = relative is { } relArg ? [Pointer(relArg.Copy.Copy)] : [];
        Emit($"matmul {p.Node.Output.Name} {name} split-k reduce{reduceStore?.Label}{(relative is null ? "" : " →f16 relattn")}", [p.Node, .. reduceStore?.Group ?? []], [.. reduceVariants],
            [Pointer(partial), Pointer(p.W), .. reducedY.Select(y => (KernelArg)Pointer(y)), .. reduceStore?.Args.Select(a => (KernelArg)Pointer(a)) ?? [],
                .. relativeArgs, TokenArg(p.X, p.RowsPerLead), .. reduceStore?.Scalars ?? []],
            [partial, .. reduceStore?.Args ?? []], relative is { } relWrite ? [.. reducedY, relWrite.Copy.Copy] : reducedY);
        if (reduceStore is not null)
        {
            var outer = _launchCondition;
            var unsplit = storeServed;
            Func<Bindings, bool> reduced = b => (outer?.Invoke(b) ?? true) && InRange(b) && Split(b) > 1;
            storeServed = unsplit is null ? reduced : b => unsplit(b) || reduced(b);
        }

        return storeServed;
    }
}
