using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

public sealed partial class GraphLowerer
{
    /// <summary>Threads per block of <c>gemm_mmq_native.cu</c> (8 warps).</summary>
    private const int NativeMmqThreads = 256;

    /// <summary>Weight rows per block of <c>gemm_mmq_native.cu</c> (the dual form: 64 rows of each matrix).</summary>
    private const int NativeMmqColumns = 128;

    /// <summary>
    /// True when the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c>) can serve this target: CUDA C++ with
    /// <see cref="DeviceFeatures.NativeGemmInt8"/> (or <c>SHARPLIGHT_NATIVE_MMQ=1</c> on a device with <c>mma.sync</c> on int8),
    /// unless <c>SHARPLIGHT_NATIVE_MMQ=0</c>, with room for its two stages of 128-token tiles.
    /// </summary>
    private bool NativeMmqAvailable => DiagnosticSwitches.NativeMmq != "0" && _compiler.CompilesCuda(_opt.Target)
                                       && (_opt.Has(DeviceFeatures.NativeGemmInt8) || (DiagnosticSwitches.NativeMmq == "1" && _opt.Has(DeviceFeatures.NativeGemmKQuant)))
                                       && 2 * NativeMmqStageBytes(128) <= _opt.MaxSharedMemory;

    /// <summary>The <c>MQN_FMT</c> id of a weight format of <c>gemm_mmq_native.cu</c>, or 0 when it does not take it.</summary>
    private static int NativeMmqFormat(DataType type)
        => type == DataType.Q4_K ? 4 : type == DataType.Q5_K ? 5 : type == DataType.Q6_K ? 6 : type == ShaderTypes.Q8_0R ? 8 : 0;

    /// <summary>
    /// True when prompt batches of [<paramref name="k"/>] weights of <paramref name="type"/> run on the hand-written int8 MMA GEMM: one of
    /// its formats, whole 256-value superblocks per row (K % 256 == 0, which also keeps Q8_0R rows 16-byte aligned).
    /// </summary>
    private bool UseNativeMmq(DataType type, long k) => NativeMmqAvailable && NativeMmqServes(type) && k % 256 == 0;

    /// <summary>
    /// True when the hand-written int8 MMA GEMM serves weights of <paramref name="type"/> on this target: one of its formats, Q6_K only
    /// where it is preferred (<see cref="NativeMmqPreferred"/>); <c>SHARPLIGHT_NATIVE_MMQ_FORMATS</c> overrides the list.
    /// </summary>
    private bool NativeMmqServes(DataType type)
    {
        int format = NativeMmqFormat(type);
        if (format == 0)
        {
            return false;
        }

        if (DiagnosticSwitches.NativeMmqFormats is { } only)
        {
            return only.Contains(format == 8 ? "q8_0" : $"q{format}_k");
        }

        return format != 6 || NativeMmqPreferred;
    }

    /// <summary>
    /// True when the hand-written int8 MMA GEMM is preferred over the f16 GEMMs for all its formats from 65 rows
    /// (<see cref="DeviceFeatures.NativeGemmInt8Preferred"/>, GeForce Ada; or forced with <c>SHARPLIGHT_NATIVE_MMQ=1</c>). Elsewhere
    /// (Blackwell) it serves Q4_K / Q5_K from 256 rows and Q8_0 from 128, the matmuls Q8_0 takes the int8 GEMMs for anyway
    /// (<see cref="MmqLargeOnlyFormats"/>), and leaves Q6_K to the f16 GEMMs.
    /// </summary>
    private bool NativeMmqPreferred => _opt.Has(DeviceFeatures.NativeGemmInt8Preferred) || DiagnosticSwitches.NativeMmq == "1";

    /// <summary>
    /// Dynamic shared memory of one stage of <c>gemm_mmq_native.cu</c>'s staged form for <paramref name="tileRows"/> tokens: the int8
    /// activation rows (144-byte stride) and their block scales, the 128 int8 weight rows and their block scale words.
    /// </summary>
    private static int NativeMmqStageBytes(int tileRows) => tileRows * 144 + tileRows * 32 + NativeMmqColumns * 144 + NativeMmqColumns * 64;

    /// <summary>
    /// Dynamic shared memory of <c>gemm_mmq_native.cu</c> for <paramref name="tileRows"/> tokens of <paramref name="type"/> weights
    /// (<c>MQN_SMEM_BYTES</c>): two stages of the staged form, or with <paramref name="raw"/> (<c>MQN_RAW</c>, Q4_K / Q5_K) the raw ring:
    /// two activation stages (<see cref="NativeMmqRawActivationStages"/>; swizzled 128-byte rows and their block scales), three weight stages (64 code bytes and the 16-byte head per
    /// row), for Q5_K two superblock slots of the 32 high-bit bytes per row, and two (d_w, m_w) tables of 4 x 128 float2.
    /// </summary>
    private static int NativeMmqSharedBytes(int tileRows, bool raw, DataType type)
        => raw ? NativeMmqRawActivationStages * (tileRows * 128 + tileRows * 32) + 3 * NativeMmqColumns * (64 + 16) + (type == DataType.Q5_K ? 2 * NativeMmqColumns * 32 : 0)
                 + 2 * NativeMmqColumns * 4 * 8
               : 2 * NativeMmqStageBytes(tileRows);

    /// <summary>Activation stages of the raw ring (<c>MQN_RXN</c>: 2, or 3 by <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RXN=3</c> for A/B runs).</summary>
    private static int NativeMmqRawActivationStages
        => DiagnosticSwitches.NativeMmqExtraMacros.TryGetValue("MQN_RXN", out var rxn) && rxn == "3" ? 3 : 2;

    /// <summary>
    /// True when Q4_K / Q5_K launches take the raw ring (<c>MQN_RAW</c>, benchmarks §189 / §191: 11-18 % fewer cycles than the staged
    /// form on the RTX 4090, bit-identical output): when its 128-token tiles fit the shared memory;
    /// <c>SHARPLIGHT_NATIVE_MMQ_MACROS=MQN_RAW=0</c> keeps the staged form.
    /// </summary>
    private bool NativeMmqRaw(DataType type)
        => (type == DataType.Q4_K || type == DataType.Q5_K) && NativeMmqSharedBytes(128, raw: true, type) <= _opt.MaxSharedMemory
           && (!DiagnosticSwitches.NativeMmqExtraMacros.TryGetValue("MQN_RAW", out var raw) || raw != "0");

    /// <summary>
    /// Activation rows from which the hand-written int8 MMA GEMM serves a matmul with weights of <paramref name="type"/>: from 65 where it
    /// is preferred (smaller batches keep the K-quant decode GEMM, or the generated int8 GEMM for its formats; RTX 4090, µs at 33 / 48 / 64
    /// rows against the K-quant decode GEMM: Q4_K [4096 → 12288] 94 / 72 / 63 vs 62 / 52 / 66, Q6_K [12288 → 4096] 107 / 108 / 109 vs
    /// 70 / 66 / 74; at 128 rows 86 vs 156 (gemm_cm2) and 140 vs 166). Elsewhere Q8_0 from 128 and the K-quants from 256 rows (RTX PRO
    /// 6000 prefill of 96 / 128 / 256 tokens against the f16 GEMMs: Mistral-7B Q4_K_M 0.75 / 0.85 / 1.02x, Qwen3.8-27B Q8_0 0.93 / 1.17 / 1.23x).
    /// </summary>
    private long NativeMmqMinRowsFor(DataType type)
        => DiagnosticSwitches.NativeMmqMinRows ?? (NativeMmqPreferred ? 65 : type == ShaderTypes.Q8_0R ? 128 : 256);

    /// <summary>Token rows of the hand-written int8 MMA GEMM's tile for <paramref name="rows"/> rows: 64 up to 64 rows, else 128.</summary>
    private static int NativeMmqTileRows(long rows) => DiagnosticSwitches.NativeMmqTileRows ?? (rows <= 64 ? 64 : 128);

    /// <summary>
    /// K split of the hand-written int8 MMA GEMM for <paramref name="tiles"/> blocks of <paramref name="steps"/> 128-value K steps (one
    /// block per SM): grids of at most half the SMs split to fill them (up to 4 ways, at least 4 steps per split).
    /// </summary>
    private int NativeMmqSplit(long tiles, long steps)
    {
        if (DiagnosticSwitches.NativeMmqSplit is { } forced)
        {
            return forced;
        }

        long sms = Math.Max(1, _opt.ComputeUnits);
        int split = tiles * 2 <= sms ? (int)Math.Min(4, sms / tiles) : 1;
        return (int)Math.Max(1, Math.Min(split, steps / 4));
    }

    /// <summary>
    /// Emits the hand-written int8 MMA GEMM of a planned matmul for the batches of <paramref name="minRows"/> to <paramref name="rowsMax"/>
    /// rows, reading the q8_1 activations <paramref name="quantized"/> (see <see cref="EmitQuantizedGemm"/>).
    /// </summary>
    private void EmitNativeMmq(MatMulPlan p, TensorRef quantized, long minRows, long rowsMax)
    {
        var (variants, scratch, arrivals) = NativeMmqVariants(p.W.Type, p.N, p.K, minRows, rowsMax, p.RowCount, "", dual: false, q8Only: null);
        Emit($"{MatMulLabel(p)} native mmq", [p.Node], variants,
            [Pointer(quantized), Pointer(p.W), Pointer(p.Y), Pointer(scratch), Pointer(arrivals), TokenArg(p.X, p.RowsPerLead)],
            [quantized, p.W], [p.Y, scratch, arrivals]);
    }

    /// <summary>True when the hand-written int8 MMA GEMM can read <paramref name="w"/> (its rows' alignment) and the q8_1 rows of <paramref name="quantized"/>.</summary>
    private static bool NativeMmqAligned(TensorRef w, TensorRef quantized)
        => quantized.ByteOffset % 16 == 0 && (w.Type == DataType.Q6_K ? w.ByteOffset % 2 == 0 : w.ByteOffset % 16 == 0);

    /// <summary>
    /// The dual gate / up form of the hand-written int8 MMA GEMM for two matmuls sharing x whose products feed one elementwise group
    /// (<paramref name="epilogue"/>, the group's CUDA form from <see cref="DualEpilogueCudaSource"/>): one launch over the interleaved
    /// rows of both matrices, the group applied in its store, for the batches from <see cref="MmqMinRows"/> rows above
    /// <paramref name="fusedBelow"/> where the separate matmuls take the int8 GEMM (instead of two GEMM launches and the elementwise
    /// launch). Where a following int8 GEMM reads the group's <paramref name="output"/> as x, the store also writes its q8_1 rows
    /// (<see cref="ProducerQ8Copy"/>), and only those when every reader takes them for the rows served. Returns the row counts it
    /// serves, or null when it does not apply.
    /// </summary>
    private Func<long, bool>? EmitNativeMmqDualGemm(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead,
        TensorRef weightA, TensorRef weightB, TensorRef y, long n, long k, string? epilogue, long fusedBelow, Value output)
    {
        if (!DiagnosticSwitches.NativeMmqDual || epilogue is null || weightA.Type != weightB.Type || rowsPerLead != 1 || !y.IsDense
            || !UseMmq(weightA.Type, n, k) || !UseNativeMmq(weightA.Type, k) || !QuantizedActivationsAllowed(nodes[0]))
        {
            return null;
        }

        long minRows = Math.Max(Math.Max(MmqMinRowsFor(weightA.Type, k), NativeMmqMinRowsFor(weightA.Type)), fusedBelow + 1);
        long rowsMax = x.Shape[0];
        if (rowsMax < minRows)
        {
            return null;
        }

        var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, minRows, rowsMax, ActivationCode.Q8_1);
        if (!NativeMmqAligned(weightA, quantized) || !NativeMmqAligned(weightB, quantized))
        {
            return null;
        }

        var tx = x;
        Func<Bindings, long> rowsOf = b => Rows(b, tx);
        Func<long, bool> serves = r => r >= minRows && r <= rowsMax;
        // The q8_1 rows of the product for the next int8 GEMM (the down projection after gate / up): written in the store instead of
        // that GEMM's quantize_q8_1 launch over y (Qwen3-8B at 2048 rows: 131 µs per layer); without f32 rows once every reader
        // of the product takes them (decided after lowering: ReadersUseCopy).
        var y8 = DiagnosticSwitches.NativeMmqDualQ8 && n % 32 == 0 ? ProducerQ8Copy(output, y, serves) : null;
        bool q8Only = false;
        if (y8 is not null)
        {
            _deferredCopyChecks.Add(() => q8Only = ReadersUseCopy(output, minRows, rowsMax));
        }

        var (variants, scratch, arrivals) = NativeMmqVariants(weightA.Type, n, k, minRows, rowsMax, rowsOf,
            epilogue.Replace("F8N_EPI2", "MQN_EPI2", StringComparison.Ordinal), dual: true, q8Only: y8 is null ? null : () => q8Only);
        Emit($"{label} native mmq", nodes, variants,
            y8 is null
                ? [Pointer(quantized), Pointer(weightA), Pointer(y), Pointer(weightB), Pointer(scratch), Pointer(arrivals), TokenArg(x, rowsPerLead)]
                : [Pointer(quantized), Pointer(weightA), Pointer(y), Pointer(weightB), Pointer(y8), Pointer(scratch), Pointer(arrivals), TokenArg(x, rowsPerLead)],
            [quantized, weightA, weightB], y8 is null ? [y, scratch, arrivals] : [y, y8, scratch, arrivals]);
        return serves;
    }

    /// <summary>
    /// The launch variants of <c>gemm_mmq_native.cu</c> for [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="type"/>
    /// at batches of <paramref name="minRows"/> to <paramref name="rowsMax"/> rows: one per (token tile rows, K split), and the split-K
    /// partial slices and arrival counters they use. The <paramref name="dual"/> form's tiles cover the interleaved rows of two matrices
    /// (2 <paramref name="n"/> rows), its source starting with <paramref name="prefix"/> (the epilogue). With <paramref name="q8Only"/> the dual
    /// form also stores the q8_1 rows of its products (<c>MQN_Y8</c>): one variant with the f32 rows, one without for when q8Only holds.
    /// </summary>
    private (KernelVariant[] Variants, TensorRef Scratch, TensorRef Arrivals) NativeMmqVariants(DataType type, long n, long k, long minRows, long rowsMax,
        Func<Bindings, long> rowsOf, string prefix, bool dual, Func<bool>? q8Only)
    {
        long tileRowsTotal = dual ? 2 * n : n;
        long columns = Grid.Div(tileRowsTotal, NativeMmqColumns);
        long steps = k / 128;
        // The split of the single form's grid (the dual form sums every product exactly as the separate GEMM does).
        long singleColumns = Grid.Div(n, NativeMmqColumns);
        int Split(long rows) => NativeMmqSplit(singleColumns * Grid.Div(rows, NativeMmqTileRows(rows)), steps);
        var configs = new SortedSet<(int TileRows, int Split)>();
        long scratchBytes = 16;
        for (long rows = minRows; rows <= rowsMax; rows++)
        {
            int split = Split(rows);
            configs.Add((NativeMmqTileRows(rows), split));
            if (split > 1)
            {
                scratchBytes = Math.Max(scratchBytes, split * rows * tileRowsTotal * 4);
            }
        }

        var buffer = SplitScratch(scratchBytes);
        var scratch = new TensorRef(buffer, 0, DataType.F32, [scratchBytes / 4], [1], null);
        var arrivals = SplitArrivals(columns * Grid.Div(rowsMax, configs.Min(c => c.TileRows)));
        // The matmul's other launches (the f16 GEMM below minRows, emitted next) take the same slot: they never run in the same step,
        // and keeping the rotation as without this GEMM keeps sibling matmuls (gate / up) on different slots, so they still run side
        // by side below minRows (Mistral-7B Q4_K_M, 96-token prefill on the RTX PRO 6000: 14.2 → 13.3 ms).
        _splitScratchNext--;
        int[] y8Modes = q8Only is null ? [0] : [1, 2];
        bool raw = NativeMmqRaw(type);
        var variants = configs.SelectMany(c => y8Modes.Select(y8 =>
        {
            var macros = Macros(("K", k), ("N", n), ("Y_STRIDE", n), ("ROW_BYTES", type.ByteSize(k) + "ull"), ("MQN_FMT", NativeMmqFormat(type)),
                ("MQN_BM", c.TileRows), ("MQN_SPLIT", c.Split), ("MQN_DUAL", dual ? 1 : 0), ("MQN_Y8", y8));
            foreach (var (name, value) in DiagnosticSwitches.NativeMmqExtraMacros)
            {
                macros[name] = value;
            }

            macros["MQN_RAW"] = raw ? "1" : "0";
            var kernel = _compiler.CompileCuda("gemm_mmq_native.cu", prefix, "gemm_mmq_native", NativeMmqThreads, NativeMmqSharedBytes(c.TileRows, raw, type),
                _opt.Target, macros, _opt.Cache);
            Func<Bindings, bool> pick = b => rowsOf(b) >= minRows && rowsOf(b) <= rowsMax && NativeMmqTileRows(rowsOf(b)) == c.TileRows && Split(rowsOf(b)) == c.Split
                                             && (y8 == 0 || q8Only!() == (y8 == 2));
            return new KernelVariant(pick, kernel, b => new Grid(Grid.Div(rowsOf(b), c.TileRows), (uint)columns, (uint)c.Split));
        })).ToArray();
        return (variants, scratch, arrivals);
    }
}
