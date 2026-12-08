using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// f16 copies of root values written by the launch that produced them (a row norm, the dual gemm_cm2), with the step row
    /// counts for which it writes the copy (from MinRows, up to MaxRows where Written is null, else where Written holds);
    /// <see cref="QuantizedActivations"/> hands them to the tensor-core GEMMs instead of launching a conversion (and converts
    /// into the same buffer for the other steps).
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Half, long MinRows, long MaxRows, Func<long, bool>? Written, long? RangeScales)> _halfCopies = [];

    /// <summary>
    /// The row-ranged f16 activation copies (<c>f16_range_scale</c> in common.slang) handed to the GEMMs, with the byte offset of
    /// their per-row scale words (the GEMMs' <c>X_RS</c> macro). A norm's output is bounded (at most √K times its largest
    /// weight), so the norm-written copies of it are plain f16 rows; every other value can exceed f16's range (a gated FFN's product,
    /// e.g. 1.5e5 in Qwen3-TTS's code predictor; a gated norm's norm · silu(z), #1147), and its copy scales the rows that reach 2^15
    /// by a power of two.
    /// </summary>
    private readonly Dictionary<TensorRef, long> _rangeScales = new(ReferenceEqualityComparer.Instance);

    /// <summary>The values whose <see cref="_halfCopies"/> entry a producing launch writes (<see cref="ProducerHalfCopy"/>), not a row norm.</summary>
    private readonly HashSet<Value> _producerHalfCopies = [];

    /// <summary>
    /// True when row norms may write the f16 copies their matmul readers take: devices with f16 tensor-core matrices, and Metal devices
    /// whose <c>gemm_sg</c> runs on tensor operations (M5 / M6, #1310: E4B's gate / up and q / k / v readers otherwise convert the
    /// norm's f32 rows in launches of their own).
    /// </summary>
    private bool NormCopyDevice => (_opt.Has(DeviceFeatures.MatrixF16) || TensorOpsGemm) && _opt.Has(DeviceFeatures.Float16);

    /// <summary>Root values read as x by a matmul over non-f32 weights (built on first use).</summary>
    private HashSet<Value>? _halfMatMulRoots;

    /// <summary>
    /// Largest step for which a row norm writes the f16 copy next to the f32 row: the skinny GEMM range, where the conversion
    /// launches are a visible share of the step (Blackwell, 27B FP8 at 16 rows: -0.8 ms per step). Larger steps convert
    /// separately, since the extra norm stores cost more than the launch saves there (171-row mixed step: +1.3 ms when the norm
    /// writes it), up to <see cref="NormCopyPrefillMinRows"/>, from where the norm writes only the copy.
    /// </summary>
    private static long NormHalfCopyMaxRows => SkinnyMaxRows;

    /// <summary>
    /// Smallest step from which a row norm whose every reader is a tensor-core GEMM writes that GEMM's activations (the f16 copy
    /// or the E4M3 rows of the fp8 GEMM) instead of the f32 row (<c>SHARPLIGHT_NORM_COPY_MIN_ROWS</c>): right above the skinny
    /// range, so decode batches of 17-127 rows skip the conversion launches too (one per row range of the Q / K / V / router
    /// readers; RTX PRO 4500, gpt-oss-20b at 32 / 64 decode rows: 12.77 / 17.86 → 12.48 / 17.54 ms per step, 72 launches fewer;
    /// Qwen3-8B-FP8 17.39 → 17.31 ms at 64). Until round 10 it was 128.
    /// </summary>
    private static long NormCopyPrefillMinRows => DiagnosticSwitches.NormCopyMinRows ?? NormHalfCopyMaxRows + 1;

    /// <summary>
    /// E4M3 activation rows written by their producer (a row norm, <see cref="AddFp8CopyOutput"/>; the attention gate; the dual FP8 pair's store,
    /// <see cref="Fp8StoreServes"/>) for the step row counts <c>Written</c> selects; the readers quantize the other steps into the same rows.
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Copy, Func<long, bool> Written)> _fp8Copies = [];

    /// <summary>
    /// GEMM launches that read a norm-written copy of a root value (by root): the nodes and the step row counts the copy serves
    /// them, with the largest row count of their x (see <see cref="ReadersUseCopy"/>).
    /// </summary>
    private readonly Dictionary<Value, List<(Node[] Nodes, long MinRows, long MaxRows, long RowsMax)>> _copyReaders = [];

    /// <summary>The readers of the norm-written q8_1 rows (<see cref="_q8Copies"/>) by value, as <see cref="_copyReaders"/> (#1778).</summary>
    private readonly Dictionary<Value, List<(Node[] Nodes, long MinRows, long MaxRows, long RowsMax)>> _normQ8Readers = [];

    /// <summary>Decisions taken once every launch is lowered (whether row norms may skip their f32 rows).</summary>
    private readonly List<Action> _deferredCopyChecks = [];

    /// <summary>
    /// The activation form the GEMMs reading <paramref name="value"/> as x take at prefill sizes when they all agree on one
    /// that a row norm can write: <see cref="ActivationCode.F16"/> (tensor-core GEMMs over 16-bit or decoded quantized weights),
    /// <see cref="ActivationCode.Fp8"/> (the fp8 GEMM), <see cref="ActivationCode.Fp4"/> (the FP4 GEMM of NVFP4 weights, #1126); else null. A prediction: whether a reader actually takes the copy is
    /// checked after lowering (<see cref="ReadersUseCopy"/>) before the norm skips its f32 rows. MaxRows bounds the steps the form
    /// serves: a reader that takes the int8 GEMMs only from a row count above <see cref="NormCopyPrefillMinRows"/> (the hand-written
    /// int8 MMA GEMM's <see cref="MmqMinRowsFor"/>, e.g. 128 rows for Q8_0 on Blackwell) reads the f16 copy below it.
    /// </summary>
    private (ActivationCode Code, long MaxRows)? PrefillCopyCode(Value value, long k)
        => PrefillCopyCode(value, k, throughReshapes: false) is { } found ? (found.Code, found.MaxRows) : null;

    /// <summary>
    /// <see cref="PrefillCopyCode(Value, long)"/>; with <paramref name="throughReshapes"/> the matmuls may also read
    /// <paramref name="value"/> through reshapes into rows of a multiple of <paramref name="k"/> values (#1117: a per-head norm's
    /// [T, heads, k] output read as [T, heads · k] by the output projection). ReaderK: the readers' row length (x's K).
    /// </summary>
    private (ActivationCode Code, long MaxRows, long ReaderK)? PrefillCopyCode(Value value, long k, bool throughReshapes)
        => PrefillCopyCode(value, k, throughReshapes, mixed: false);

    /// <summary>
    /// Whether the readers of <paramref name="value"/> at prefill sizes are fp8 GEMMs and f16 tensor-core GEMMs, both, and nothing else
    /// (#1214: a gated DeltaNet layer's pre-norm read by the fp8 in-projection and the 16-bit β / α projection): the norm then writes
    /// the E4M3 rows for the former and the f16 copy for the latter (<see cref="AddFp8CopyOutput"/>, <see cref="AddHalfCopyOutputs"/>),
    /// and leaves out its f32 rows where every reader takes its copy. Readers that switch to the int8 GEMMs at some row count do not mix.
    /// <c>SHARPLIGHT_NORM_MIXED_COPIES=0</c> disables it.
    /// </summary>
    private bool MixedPrefillReaders(Value value, long k)
        => DiagnosticSwitches.NormMixedCopies && PrefillCopyCode(value, k, throughReshapes: false, mixed: true) is { MaxRows: long.MaxValue };

    /// <summary>
    /// <see cref="PrefillCopyCode(Value, long, bool)"/>; with <paramref name="mixed"/>, only for readers of both forms
    /// (<see cref="ActivationCode.Fp8"/> and <see cref="ActivationCode.F16"/>, reported as Fp8), else null.
    /// </summary>
    private (ActivationCode Code, long MaxRows, long ReaderK)? PrefillCopyCode(Value value, long k, bool throughReshapes, bool mixed)
    {
        if (!DiagnosticSwitches.NormPrefillCopy || !NormCopyDevice)
        {
            return null;
        }

        ActivationCode? code = null;
        long maxRows = long.MaxValue;
        long readerK = k;
        bool any = false;
        bool fp8Readers = false;
        bool f16Readers = false;
        // Reshapes of the value read through (throughReshapes only; otherwise readers are matched by root, as always). The inputs
        // reading the value or one of its views, in segment order (a view's readers follow its reshape).
        var views = throughReshapes ? new HashSet<Value> { value } : [];
        var pending = new SortedSet<NodeInput>(ReadersOfRoot(value), s_segmentOrder);
        if (throughReshapes)
        {
            AddReadersOf(pending, value, null);
        }

        while (pending.Count > 0)
        {
            var (node, i, _) = pending.Min;
            pending.Remove(pending.Min);
            if (throughReshapes && node.Op.Name == "Reshape" && i == 0 && !_segmentOutputs.Contains(node.Output))
            {
                if (views.Add(node.Output))
                {
                    AddReadersOf(pending, node.Output, new NodeInput(node, i, NodePosition(node)));
                }

                continue;
            }

            // Codebook products whose decoded panels serve every prefill step read the f16 copy on the panels' GEMMs (#635).
            if (!throughReshapes && i == 0 && CodebookPanelReader(node, NormCopyPrefillMinRows))
            {
                if (!mixed && code is { } other && other != ActivationCode.F16)
                {
                    return null;
                }

                f16Readers = true;
                code ??= ActivationCode.F16;
                any = true;
                continue;
            }

            if (node.Op.Name != "MatMul" || i != 0 || node.Inputs.Length < 2 || node.Inputs[1].Type == DataType.F32
                || FullPrecisionWeights(node.Inputs[1].Type))
            {
                return null;
            }

            if (throughReshapes)
            {
                // Every reader takes rows of the same length, whole norm rows each (rank 3: rows of a batch-leading x, #1797).
                var xShape = node.Inputs[0].Shape;
                if (xShape.Rank is < 2 or > 3 || xShape[-1].IsSymbolic || xShape[-1].Fixed % k != 0 || (any && xShape[-1].Fixed != readerK))
                {
                    return null;
                }

                readerK = xShape[-1].Fixed;
            }

            // The weights' stored type (repacked formats such as Q8_0R decide the GEMM), else the graph's.
            var w = node.Inputs[1];
            var type = ReaderWeightType(w);
            long n = w.Shape.Rank > 0 ? w.Shape.Dims[0].Fixed : 0;
            bool int8Gemm = TakesInt8Gemm(node, type, n, readerK);
            ActivationCode reader = UseNativeFp4Gemm(node, type, n, readerK, readerK, n) ? ActivationCode.Fp4
                : UseFp8Gemm(w.Weight, type, readerK) && !int8Gemm ? ActivationCode.Fp8
                : int8Gemm ? ActivationCode.Q8_1 : ActivationCode.F16;
            if (reader == ActivationCode.Q8_1 && MmqMinRowsFor(type, n, readerK) - 1 >= NormCopyPrefillMinRows)
            {
                reader = ActivationCode.F16;
                maxRows = Math.Min(maxRows, MmqMinRowsFor(type, n, readerK) - 1);
            }

            if (reader == ActivationCode.Q8_1 || (!mixed && code is { } c && c != reader))
            {
                return null;
            }

            fp8Readers |= reader == ActivationCode.Fp8;
            f16Readers |= reader == ActivationCode.F16;
            code = reader;
            any = true;
        }

        if (mixed)
        {
            return fp8Readers && f16Readers ? (ActivationCode.Fp8, maxRows, readerK) : null;
        }

        return any && code is { } found ? (found, maxRows, readerK) : null;
    }

    /// <summary>
    /// Largest step for which a row norm writes the f16 copy of a value whose readers take the int8 GEMMs above it (see
    /// <see cref="PrefillCopyCode(Value, long)"/>), by value; values not listed get the copy for every step from <see cref="NormCopyPrefillMinRows"/>.
    /// </summary>
    private readonly Dictionary<Value, long> _prefillCopyMaxRows = [];

    /// <summary>
    /// Adds a complete row-ranged f16 copy output (<see cref="RowNormKernelSource.CompleteRangedHalfOutputs"/>) to a row norm of
    /// <paramref name="rowLength"/>-value rows for each pass-2 value that no norm bounds (an output of elementwise work after the norm, e.g.
    /// the residual sum of a <c>RmsNorm+fused[Add]</c> post-norm) and whose matmul readers are all f16 tensor-core GEMMs over f16 / bf16 weights
    /// (#2349: a Gemma 4 layer's per-layer-input gate [2560 → 256] read the post-FFN residual sum through its own <c>to_f16_ranged</c>
    /// launch at every decode step). The copy is written from the first row count that converts x for an f16 GEMM on; it is
    /// <see cref="ProducerHalfCopy"/>'s copy, so readers convert only the steps it is not written for. Only where the norm keeps its rows in
    /// registers (one 256-thread workgroup per row, at most <see cref="RowNormKernelSource.MaxUnrolledIterations"/> values per thread, no
    /// wide workgroups or subgroup rows) and not for a matmul's separate epilogue. <c>SHARPLIGHT_NORM_COMPLETE_RANGE=0</c> disables it.
    /// Returns the outputs (by pass-2 index) with their scale word offsets and guards.
    /// </summary>
    private Dictionary<int, (long ScaleOffset, string Guard)> AddCompleteHalfCopyOutputs(IReadOnlyList<Value>? values,
        List<(TensorRef Ref, string Expr)> pass2Outputs, long rowLength)
    {
        var result = new Dictionary<int, (long ScaleOffset, string Guard)>();
        if (values is null || !DiagnosticSwitches.NormCompleteRangedCopy || !DiagnosticSwitches.NormHalfCopy || !DiagnosticSwitches.F16RangeGuard
            || !NormCopyDevice || _launchCondition is not null || !_opt.Has(DeviceFeatures.SubgroupOps) || RowNormWideThreads(rowLength) > 0
            || RowNormSubgroupRows(rowLength, fp8Copy: false, otherCopy: false) > 0
            || (rowLength + RowNormThreadsFor(rowLength) - 1) / RowNormThreadsFor(rowLength) > RowNormKernelSource.MaxUnrolledIterations)
        {
            return result;
        }

        long minRows = Math.Min(SkinnyHalfMinRows, MatvecMaxRows + 1);
        int count = pass2Outputs.Count;
        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            if (pass2Outputs[i].Expr.Trim() == "nrm" || value.Type != DataType.F32 || y.Shape.Length == 0 || y.Shape[^1] != rowLength
                || RootOf(value) != value || _halfCopies.ContainsKey(value) || !F16WeightReadersOnly(value, rowLength)
                || ProducerHalfCopy(value, y, rows => rows >= minRows) is not { } half || !_rangeScales.TryGetValue(half, out long scales))
            {
                continue;
            }

            result[pass2Outputs.Count] = (scales, $"p.rows >= {minRows}u");
            pass2Outputs.Add((new TensorRef(_arena, half.ByteOffset, DataType.F16, y.Shape, TensorRef.DenseStrides(y.Shape), y.Symbol), pass2Outputs[i].Expr));
        }

        return result;
    }

    /// <summary>
    /// True when <paramref name="value"/> is read as x by at least one matmul and every matmul reading it (or a view of it) as x has f16 or
    /// bf16 weights (stored type), the products that read an f16 copy at every row count from the skinny GEMM's on, in rows of
    /// <paramref name="rowLength"/> values (the copy's range scales are per norm row: a reader joining several norm rows into one of its
    /// rows through a reshape, such as a per-head gated norm before an output projection, needs one scale per joined row).
    /// </summary>
    private bool F16WeightReadersOnly(Value value, long rowLength)
    {
        bool any = false;
        foreach (var (node, i, _) in ReadersOfRoot(value))
        {
            if (node.Op.Name is not ("MatMul" or "MatMulId" or "CodebookMatMul"))
            {
                continue;
            }

            if (node.Op.Name != "MatMul" || i != 0 || node.Inputs.Length < 2 || node.Inputs[0].Shape.Rank == 0 || node.Inputs[0].Shape[-1].IsSymbolic
                || node.Inputs[0].Shape[-1].Fixed != rowLength)
            {
                return false;
            }

            var type = ReaderWeightType(node.Inputs[1]);
            if (type != DataType.F16 && type != DataType.BF16)
            {
                return false;
            }

            any = true;
        }

        return any;
    }

    /// <summary>
    /// Adds an f16 copy output to a row norm for each pass-2 output that a tensor-core matmul reads as x: the norm stores the
    /// same value rounded to f16 next to the f32 row (bit-identical to the separate conversion) for steps of
    /// <see cref="NormHalfCopyMaxRows"/> rows or fewer where some GEMM reads an f16 copy, and from
    /// <see cref="NormCopyPrefillMinRows"/> rows where every reader is an f16 tensor-core GEMM, or one of them and the rest fp8 GEMMs
    /// (<see cref="MixedPrefillReaders"/>; <paramref name="prefill"/> gets
    /// those values). Needs f16 tensor-core matrices; <c>SHARPLIGHT_NORM_HALF_COPY=0</c> disables it.
    /// <para>
    /// #1147: the readers may take <c>group</c> consecutive norm rows as one row of theirs through reshapes (the per-head gated norm before
    /// a gated DeltaNet layer's output projection, <c>SHARPLIGHT_NORM_GROUPED_COPY</c>): the copy is then laid out in the readers' rows
    /// (the same bytes) and written from the prefill rows on only. A value the norm does not bound (an output of elementwise work after
    /// the norm, e.g. the gated product norm · silu(z)) gets a row-ranged copy (<c>SHARPLIGHT_F16_RANGE</c>), also from the prefill rows on
    /// only: the norm writes it unscaled and flags the reader rows reaching 2^15 (<see cref="RowNormKernelSource.RangedHalfOutputs"/>),
    /// and the fixup after the norm (<paramref name="ranged"/>, see <see cref="EmitRangeFixup(string, Node[], TensorRef, TensorRef, TensorRef, long, Func{Bindings, long}, KernelArg, Func{Bindings, bool}, bool)"/>)
    /// completes those rows. Its flags are an output of the norm (<c>Flags</c>, an index of <paramref name="pass2Outputs"/>).
    /// </para>
    /// </summary>
    private void AddHalfCopyOutputs(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs,
        Dictionary<int, string> guards, List<Value> prefill, List<RangedNormCopy> ranged)
    {
        if (values is null || !DiagnosticSwitches.NormHalfCopy || !NormCopyDevice)
        {
            return;
        }

        long minRows = Math.Min(SkinnyHalfMinRows, MatvecMaxRows + 1);
        long maxRows = NormHalfCopyMaxRows;
        long prefillRows = NormCopyPrefillMinRows;
        int count = pass2Outputs.Count;
        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
            if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || k % 8 != 0
                || RootOf(value) != value || _halfCopies.ContainsKey(value) || !HalfMatMulRoots().Contains(value))
            {
                continue;
            }

            long elements = y.Shape.Aggregate(1L, (a, d) => a * d);
            var prefillCode = PrefillCopyCode(value, k);
            bool large = prefillCode?.Code == ActivationCode.F16 || MixedPrefillReaders(value, k);
            long prefillMax = prefillCode is { Code: ActivationCode.F16 } single ? single.MaxRows : long.MaxValue;
            long readerK = k;
            if (!large && DiagnosticSwitches.NormGroupedCopy && PrefillCopyCode(value, k, throughReshapes: true) is { Code: ActivationCode.F16 } grouped
                && grouped.ReaderK != k && y.Shape.Length > 0 && (elements / y.Shape[0]) % grouped.ReaderK == 0)
            {
                // Whole reader rows per leading index, so that the fixup's row count follows the step's.
                large = true;
                readerK = grouped.ReaderK;
                prefillMax = grouped.MaxRows;
            }

            long group = readerK / k;
            // Only the norm's own value is bounded (at most √K times its largest weight); outputs of elementwise work after it are not.
            bool unbounded = DiagnosticSwitches.F16RangeGuard && pass2Outputs[i].Expr.Trim() != "nrm";
            bool small = minRows <= maxRows && group == 1 && !unbounded;
            // The ranged copies share one flags buffer (RangeFlags), which each fixup clears: at most one per norm launch.
            if ((!small && !large) || (unbounded && ranged.Count > 0))
            {
                continue;
            }

            long readerRows = elements / readerK;
            long[] shape = unbounded ? [readerRows + RangeScaleRows(readerRows, readerK), readerK] : [readerRows, readerK];
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, DataType.F16.ByteSize(shape[0] * shape[1]));
            var half = new TensorRef(_arena, offset, DataType.F16, shape, TensorRef.DenseStrides(shape), y.Symbol);
            if (!_rootScratch.TryGetValue(value, out var list))
            {
                _rootScratch[value] = list = [];
            }

            list.Add(allocation);
            bool Written(long rows) => (small && rows >= minRows && rows <= maxRows) || (large && rows >= prefillRows && rows <= prefillMax);
            long? scales = unbounded ? readerRows * readerK * 2 : null;
            _halfCopies[value] = (half, minRows, maxRows, large ? Written : null, scales);
            if (scales is { } scaleOffset)
            {
                _rangeScales[half] = scaleOffset;
            }

            if (group > 1)
            {
                _copyRowGroups[value] = group;
            }

            // The guards count norm rows (group of them per reader row).
            string smallGuard = $"(p.rows >= {minRows}u && p.rows <= {maxRows}u)";
            string largeGuard = prefillMax == long.MaxValue ? $"p.rows >= {prefillRows * group}u" : $"(p.rows >= {prefillRows * group}u && p.rows <= {prefillMax * group}u)";
            guards[pass2Outputs.Count] = !large ? smallGuard : small ? $"{smallGuard} || {largeGuard}" : largeGuard;
            if (large && prefillMax != long.MaxValue)
            {
                _prefillCopyMaxRows[value] = prefillMax;
            }

            // The norm stores the copy in its own shape (the same dense bytes as the readers' rows).
            pass2Outputs.Add((new TensorRef(_arena, offset, DataType.F16, y.Shape, TensorRef.DenseStrides(y.Shape), y.Symbol), pass2Outputs[i].Expr));
            if (unbounded)
            {
                var flags = RangeFlags(readerRows);
                ranged.Add(new RangedNormCopy(pass2Outputs.Count - 1, i, pass2Outputs.Count, group, readerK, half, flags, Written));
                pass2Outputs.Add((flags, "0"));
            }

            if (large)
            {
                prefill.Add(value);
            }
        }
    }

    /// <summary>
    /// Adds an output of E4M3 activation rows (the fp8 GEMM's x, see <see cref="RowNormKernelSource.Fp8Output"/>) for the first
    /// pass-2 value every reader of which is an fp8 GEMM (or, <see cref="MixedPrefillReaders"/>, an fp8 or an f16 tensor-core GEMM), written for steps of <see cref="NormCopyPrefillMinRows"/> rows or more
    /// (smaller steps quantize separately into the same rows). Returns the output's index, or null.
    /// </summary>
    private (int Index, long Group)? AddFp8CopyOutput(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs, int count, List<Value> prefill)
    {
        // Batch-invariant serving (#1697): the norm codes the same f32 values it would store (its pass-2 expression) with quantize_fp8's
        // arithmetic (e4m3_group_scale / e4m3_pack4), so its E4M3 rows from NormCopyPrefillMinRows rows are those quantize_fp8 writes for
        // smaller steps, bit for bit.
        if (values is null || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize != 32
            || (BatchInvariantGemmForms && !DiagnosticSwitches.BatchInvariantFp8NormCopy))
        {
            return null;
        }

        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
            // The row passes through shared memory (4 bytes per value, next to the norm's own 1 KB).
            if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || k % 128 != 0
                || k * 4 + 1024 > _opt.MaxSharedMemory || RootOf(value) != value || _fp8Copies.ContainsKey(value))
            {
                continue;
            }

            // The GEMMs read the norm's rows directly, or (#1117) `group` consecutive norm rows as one row of theirs through reshapes
            // (per-head norms of an output projection's input): the norm then writes its row as part `row % group` of the reader's row.
            long readerK = PrefillCopyCode(value, k)?.Code == ActivationCode.Fp8 || MixedPrefillReaders(value, k) ? k
                : DiagnosticSwitches.NormGroupedCopy && PrefillCopyCode(value, k, throughReshapes: true) is { Code: ActivationCode.Fp8 } grouped ? grouped.ReaderK : 0;
            if (readerK == 0 || readerK % 128 != 0)
            {
                continue;
            }

            long group = readerK / k;
            long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / readerK;
            // With the hand-written FP8 GEMM, room for the dense copy of the scales after the rows.
            long allocatedRows = Fp8ActivationRows(rows, readerK + readerK / 32);
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, allocatedRows * (readerK + readerK / 32));
            if (!_rootScratch.TryGetValue(value, out var list))
            {
                _rootScratch[value] = list = [];
            }

            list.Add(allocation);
            long[] shape = [allocatedRows, readerK + readerK / 32];
            var copy = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), y.Symbol);
            NoteDenseScales(copy, rows);
            _fp8Copies[value] = (copy, r => r >= NormCopyPrefillMinRows);
            if (group > 1)
            {
                _copyRowGroups[value] = group;
            }

            long[] words = [allocatedRows, (readerK + readerK / 32) / 4];
            var wordRef = new TensorRef(_arena, offset, DataType.U32, words, TensorRef.DenseStrides(words), y.Symbol);
            NoteDenseScales(wordRef, rows);
            pass2Outputs.Add((wordRef, pass2Outputs[i].Expr));
            prefill.Add(value);
            return (pass2Outputs.Count - 1, group);
        }

        return null;
    }

    /// <summary>
    /// Norm rows per reader row of the norm-written copies whose readers take several norm rows as one of theirs (see
    /// <see cref="AddFp8CopyOutput"/>), by value; the norm's row-count guards (step rows of the readers) scale by it.
    /// </summary>
    private readonly Dictionary<Value, long> _copyRowGroups = [];

    /// <summary>
    /// q8_1 activation rows written by a row norm (see <see cref="AddQ8CopyOutput"/>): the copy as the int-dot matvecs and int8 GEMMs read
    /// it ([rows, K + K / 4] bytes), the reader row length K and the step row counts it is written for.
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Copy, long K, Func<long, bool> Written)> _q8Copies = [];

    /// <summary>
    /// Largest step for which a row norm writes the q8_1 rows of the integer-dot matvecs reading its output: the int-dot range of the
    /// K-quants (<see cref="IntDotMaxRows"/>); readers with a larger range (Q8_0) quantize the larger steps into the same rows.
    /// </summary>
    private const long NormQ8CopyMaxRows = 8;

    /// <summary>
    /// The row length of the int-dot matvecs (dense or expert) that read <paramref name="value"/> as x, when there are some and every one
    /// reads rows of one length (a multiple of <paramref name="rowLength"/>); else null. Other readers (f32 weights, other kernels) read
    /// the f32 rows. <paramref name="firstRow"/>: the smallest step row count from which one of them takes the int-dot matvec
    /// (<see cref="IntDotFirstRow"/>; 1 for expert readers), so a norm writes no q8_1 rows for single rows that all of them read in f32
    /// (#2462: Q8_0 on WebGPU, CUDA, Metal).
    /// </summary>
    private long? Q8ReaderRow(Value value, long rowLength, out long firstRow)
    {
        long? row = null;
        firstRow = long.MaxValue;
        foreach (var node in _seg.Nodes)
        {
            if (node.Op.Name is not ("MatMul" or "MatMulId") || node.Inputs.Length < 2 || RootOf(node.Inputs[0]) != value
                || node.Inputs.Skip(1).Any(v => RootOf(v) == value))
            {
                continue;
            }

            var w = node.Inputs[1];
            var type = ReaderWeightType(w);
            long k = node.Inputs[0].Shape[-1].IsSymbolic ? 0 : node.Inputs[0].Shape[-1].Fixed;
            bool intDot = k > 0 && type != DataType.F32 && (node.Op.Name == "MatMul" ? UseIntDotMatvec(node, type, k) : UseIntDotExpertMatvec(node, type, k));
            if (!intDot)
            {
                continue;   // e.g. an f32 router: reads the f32 rows
            }

            if (k % rowLength != 0 || (row is { } r && r != k))
            {
                return null;
            }

            row = k;
            firstRow = Math.Min(firstRow, node.Op.Name == "MatMul" ? IntDotFirstRow(type) : 1);
        }

        return row;
    }

    /// <summary>
    /// The first step row count from which a row norm writes the q8_1 rows of the int8 GEMMs reading <paramref name="value"/> as x (rows of
    /// <paramref name="k"/> values; the smallest <see cref="Int8GemmMinRows"/> of those readers, #1778, and at least <paramref name="minRows"/>
    /// or <c>SHARPLIGHT_NORM_Q8_PREFILL_MIN_ROWS</c>), or null where none does or <c>SHARPLIGHT_NORM_Q8_PREFILL=0</c>. Smaller steps of those
    /// readers quantize into the same rows.
    /// </summary>
    private long? NormQ8PrefillFrom(Value value, long k, long minRows)
        => DiagnosticSwitches.NormQ8Prefill && Int8GemmMinRows(value, k) is { } from
            ? Math.Max(from, Math.Max(DiagnosticSwitches.NormQ8PrefillMinRows ?? minRows, NormQ8CopyMaxRows + 1))
            : null;

    /// <summary>
    /// Adds an output of q8_1 activation rows (the int-dot matvecs' and int8 GEMMs' x, see <see cref="RowNormKernelSource.Q8Output"/>) for
    /// the first pass-2 value that int-dot matvecs or int8 GEMMs read as x: written for steps of up to <see cref="NormQ8CopyMaxRows"/> rows
    /// (decode) where int-dot matvecs read it, and from the int8 GEMMs' first row count on (<see cref="NormQ8PrefillFrom"/>, prompt steps,
    /// #1778; from <paramref name="prefillMinRows"/> rows on at least); those readers then launch no quantization of their own for these steps.
    /// Returns the output's index and the guard, or null.
    /// </summary>
    private (int Index, long ReaderRow, string Guard, Value Value, long? From)? AddQ8CopyOutput(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs,
        int count, long prefillMinRows)
    {
        if (values is null || DiagnosticSwitches.NoNormQ8Copy || !_opt.Has(DeviceFeatures.SubgroupOps) || !_opt.Has(DeviceFeatures.IntDot)
            || _opt.SubgroupSize < 8)
        {
            return null;
        }

        for (int i = 0; i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            long rowLength = y.Shape.Length == 0 ? 0 : y.Shape[^1];
            if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || rowLength % 32 != 0 || rowLength == 0
                || rowLength * 4 + 1024 > _opt.MaxSharedMemory || RootOf(value) != value || _q8Copies.ContainsKey(value)
                || Graph.Optimization.QuantizedProducts.IsInt8(value))
            {
                continue;
            }

            long? decodeRow = Q8ReaderRow(value, rowLength, out long firstRow);
            long k = decodeRow ?? rowLength;
            long? from = NormQ8PrefillFrom(value, k, prefillMinRows);
            long elements = y.Shape.Aggregate(1L, (a, d) => a * d);
            // Decode steps from the readers' first int-dot row count on (none where every reader keeps up to 8 rows in f32).
            long firstDecode = Math.Max(1, firstRow);
            long upTo = decodeRow is not null && firstDecode <= NormQ8CopyMaxRows ? NormQ8CopyMaxRows : 0;
            if ((upTo == 0 && from is null) || elements % k != 0)
            {
                continue;
            }

            long rows = elements / k;
            long rowBytes = k + k / 4;
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, rows * rowBytes);
            if (!_rootScratch.TryGetValue(value, out var list))
            {
                _rootScratch[value] = list = [];
            }

            list.Add(allocation);
            long[] shape = [rows, rowBytes];
            var copy = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), y.Symbol);
            long fromRows = from ?? long.MaxValue;
            _q8Copies[value] = (copy, k, r => (r >= firstDecode && r <= upTo) || r >= fromRows);
            long[] words = [rows, rowBytes / 4];
            pass2Outputs.Add((new TensorRef(_arena, offset, DataType.U32, words, TensorRef.DenseStrides(words), y.Symbol), pass2Outputs[i].Expr));
            long normRowsPerReaderRow = k / rowLength;
            var guards = new List<string>();
            if (upTo > 0)
            {
                guards.Add(firstDecode > 1
                    ? $"(p.rows >= {firstDecode * normRowsPerReaderRow}u && p.rows <= {upTo * normRowsPerReaderRow}u)"
                    : $"p.rows <= {upTo * normRowsPerReaderRow}u");
            }

            if (from is { } f)
            {
                guards.Add($"p.rows >= {f * normRowsPerReaderRow}u");
            }

            return (pass2Outputs.Count - 1, k, guards.Count == 1 ? guards[0] : $"({string.Join(" || ", guards)})", value, from);
        }

        return null;
    }

    /// <summary>
    /// Root values whose producer-written q8_1 rows (<see cref="_producerQ8Copies"/>) hold integer codes with unit block scales
    /// (<see cref="AddIntegerQ8CopyOutput"/>): the readers of such int8 codes take them like their own <c>Q8_INTEGER</c> quantization.
    /// </summary>
    private readonly HashSet<Value> _integerQ8Copies = [];

    /// <summary>
    /// The first step row count from which the row kernel producing <paramref name="value"/> (as <paramref name="y"/>) writes its q8_1
    /// rows in the integer form (<see cref="AddIntegerQ8CopyOutput"/>), or null where it does not: int8 codes of a static quantization
    /// (<see cref="Graph.Optimization.QuantizedProducts.IsInt8"/>) read as x by int8 GEMMs (<see cref="Int8GemmMinRows"/>, from that row count),
    /// on devices with subgroup operations, rows of a multiple of 32 values that fit the kernel's shared row. <c>SHARPLIGHT_INTEGER_Q8_COPY=0</c>
    /// disables it.
    /// </summary>
    private long? IntegerQ8CopyFrom(Value value, TensorRef y)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (!DiagnosticSwitches.IntegerQ8Copy || !_opt.Has(DeviceFeatures.SubgroupOps) || _opt.SubgroupSize < 8 || value.Type != DataType.F32
            || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || k % 32 != 0 || k == 0 || k * 4 + 1024 > _opt.MaxSharedMemory
            || RootOf(value) != value || _q8Copies.ContainsKey(value) || _producerQ8Copies.ContainsKey(value)
            || !Graph.Optimization.QuantizedProducts.IsInt8(value))
        {
            return null;
        }

        return Int8GemmMinRows(value, k);
    }

    /// <summary>
    /// Adds an output of q8_1 rows in the integer form (codes as they are, block scale 1; <see cref="RowNormKernelSource.Q8Integer"/>) for
    /// the first pass-2 value whose int8 GEMM readers take them (<see cref="IntegerQ8CopyFrom"/>), written from their first row count on
    /// (#1702): the static QDQ files' activation codes <c>Clip(Round(x / s))</c>, so that their GEMMs launch no <c>quantize_q8_1</c> and
    /// (where every reader takes the rows, <see cref="ReadersUseCopy"/>) the kernel skips the codes' f32 rows. Smaller steps quantize into the
    /// same rows. Returns the output's index, the value and the first row count, or null.
    /// </summary>
    private (int Index, long ReaderRow, Value Value, long From)? AddIntegerQ8CopyOutput(IReadOnlyList<Value>? values, List<(TensorRef Ref, string Expr)> pass2Outputs,
        int count)
    {
        for (int i = 0; values is not null && i < count && i < values.Count; i++)
        {
            var value = values[i];
            var y = pass2Outputs[i].Ref;
            if (IntegerQ8CopyFrom(value, y) is not { } from || ProducerQ8Copy(value, y, rows => rows >= from) is not { } copy)
            {
                continue;
            }

            _integerQ8Copies.Add(value);
            long[] words = [copy.Shape[0], copy.Shape[1] / 4];
            pass2Outputs.Add((new TensorRef(_arena, copy.ByteOffset, DataType.U32, words, TensorRef.DenseStrides(words), y.Symbol), pass2Outputs[i].Expr));
            return (pass2Outputs.Count - 1, y.Shape[^1], value, from);
        }

        return null;
    }

    /// <summary>
    /// q8_1 rows of root values written by the launch that produced them (the int8 MMA GEMM's dual gate / up store, see
    /// <see cref="ProducerQ8Copy"/>): the copy ([rows, K + K / 4] bytes), the row length K and the step row counts it is written for.
    /// </summary>
    private readonly Dictionary<Value, (TensorRef Copy, long K, Func<long, bool> Written)> _producerQ8Copies = [];

    /// <summary>
    /// The q8_1 rows of <paramref name="value"/> (the output <paramref name="y"/> of a launch about to be emitted) for that launch to
    /// write for the step row counts where <paramref name="written"/> holds (other steps quantize into them). The callers check that a
    /// reader takes q8_1 rows (an int8 GEMM, <see cref="Int8GemmMinRows"/>, or the single-row int-dot matvec, <see cref="IntDotSingleRowReader"/>).
    /// Several launches of the value (the dual int-dot matvec at one row, the dual int8 GEMM for larger batches) write the same rows,
    /// each for its own row counts.
    /// </summary>
    private TensorRef? ProducerQ8Copy(Value value, TensorRef y, Func<long, bool> written)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || k % 32 != 0 || k == 0
            || RootOf(value) != value || _q8Copies.ContainsKey(value))
        {
            return null;
        }

        if (_producerQ8Copies.TryGetValue(value, out var existing))
        {
            if (existing.K != k || existing.Copy.Shape[0] * k != y.Shape.Aggregate(1L, (a, d) => a * d))
            {
                return null;
            }

            var before = existing.Written;
            _producerQ8Copies[value] = (existing.Copy, k, rows => before(rows) || written(rows));
            return existing.Copy;
        }

        long rows = y.Shape.Aggregate(1L, (a, d) => a * d) / k;
        long rowBytes = k + k / 4;
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, rows * rowBytes);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        long[] shape = [rows, rowBytes];
        var copy = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), y.Symbol);
        _producerQ8Copies[value] = (copy, k, written);
        return copy;
    }

    /// <summary>
    /// The first step row count from which a matmul of the segment reads <paramref name="value"/> as x (rows of <paramref name="k"/>
    /// values) on the int8 GEMMs (the smallest <see cref="MmqMinRowsFor"/> of those readers), or null when none does.
    /// </summary>
    private long? Int8GemmMinRows(Value value, long k)
    {
        long? first = null;
        foreach (var node in _seg.Nodes)
        {
            if (node.Op.Name != "MatMul" || node.Inputs.Length < 2 || RootOf(node.Inputs[0]) != value || node.Inputs[1].Shape.Rank != 2
                || node.Inputs[0].Shape[-1].IsSymbolic || node.Inputs[0].Shape[-1].Fixed != k)
            {
                continue;
            }

            var w = node.Inputs[1];
            var type = ReaderWeightType(w);
            if (type != DataType.F32 && TakesInt8Gemm(node, type, w.Shape.Dims[0].Fixed, k))
            {
                long from = MmqMinRowsFor(type, w.Shape.Dims[0].Fixed, k);
                first = first is { } f ? Math.Min(f, from) : from;
            }
        }

        return first;
    }

    /// <summary>
    /// The producer-written q8_1 rows of <paramref name="root"/> and the step row counts they are written for, when they serve x (the
    /// root's own dense rows of <paramref name="k"/> values: one activation row per row of x, or <paramref name="rowsPerLead"/> per row as
    /// the per-item rows of an expert product's x, which the expert-grouped int8 MMA GEMM writes, #1455); else null.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written)? ProducerQ8CopyOf(Value root, TensorRef x, long xStride, long k, long rowsPerLead)
        => _producerQ8Copies.TryGetValue(root, out var copy) && (rowsPerLead == 1 || copy.Copy.Shape[0] == x.Shape[0] * rowsPerLead) && xStride == k && copy.K == k
           && x.ByteOffset == Ref(root).ByteOffset
            ? (copy.Copy, copy.Written) : null;

    /// <summary>
    /// The norm-written q8_1 rows of <paramref name="root"/> and the step row counts they are written for, when they serve x (the root's
    /// own dense rows of <paramref name="k"/> values, one activation row per row of x); else null.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written)? NormQ8Copy(Value root, TensorRef x, long xStride, long k, long rowsPerLead)
        => _q8Copies.TryGetValue(root, out var copy) && rowsPerLead == 1 && xStride == k && copy.K == k && x.ByteOffset == Ref(root).ByteOffset
            ? (copy.Copy, copy.Written) : null;

    /// <summary>
    /// The producer-written E4M3 rows of <paramref name="root"/> and the step row counts they are written for, when they serve x
    /// (the root's own dense rows of <paramref name="k"/> values); else null.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written)? NormFp8Copy(Value root, TensorRef x, long xStride, long k)
        => _fp8Copies.TryGetValue(root, out var copy) && xStride == k && copy.Copy.Shape[1] == k + k / 32 && x.ByteOffset == Ref(root).ByteOffset
            ? copy : null;

    /// <summary>Notes that <paramref name="nodes"/> read <paramref name="result"/> as x for steps of <paramref name="minRows"/> to <paramref name="maxRows"/> rows, when it is a norm-written copy of <paramref name="root"/>.</summary>
    private void NoteCopyReader(Value root, TensorRef result, Node[] nodes, long minRows, long maxRows, long rowsMax)
    {
        bool half = _halfCopies.TryGetValue(root, out var h) && h.Half.ByteOffset == result.ByteOffset;
        bool fp8 = _fp8Copies.TryGetValue(root, out var f) && f.Copy.ByteOffset == result.ByteOffset;
        bool q8 = _producerQ8Copies.TryGetValue(root, out var q) && q.Copy.ByteOffset == result.ByteOffset;
        if (result.Buffer == _arena && _q8Copies.TryGetValue(root, out var nq) && nq.Copy.ByteOffset == result.ByteOffset)
        {
            // Kept apart: a reader of these rows converts the steps the norm does not write from the f32 rows (#1778).
            if (!_normQ8Readers.TryGetValue(root, out var q8Readers))
            {
                _normQ8Readers[root] = q8Readers = [];
            }

            q8Readers.Add((nodes, minRows, maxRows, rowsMax));
            return;
        }

        bool split = _splitCopies.TryGetValue(root, out var sc) && sc.Copy.ByteOffset == result.ByteOffset;
        bool fp4 = _fp4Copies.TryGetValue(root, out var f4) && f4.Copy.ByteOffset == result.ByteOffset;
        if (result.Buffer != _arena || (!half && !fp8 && !q8 && !split && !fp4))
        {
            return;
        }

        if (!_copyReaders.TryGetValue(root, out var readers))
        {
            _copyReaders[root] = readers = [];
        }

        readers.Add((nodes, minRows, maxRows, rowsMax));
    }

    /// <summary>
    /// True when every node of the segment reading <paramref name="value"/> (or a view of it) is a GEMM that takes its
    /// norm-written copy for all steps of <paramref name="fromRows"/> to <paramref name="toRows"/> rows, and the value is not a
    /// segment output: the norm then need not write the f32 rows for those steps.
    /// </summary>
    private bool ReadersUseCopy(Value value, long fromRows, long toRows = long.MaxValue) => ReadersTakeCopy(_copyReaders, value, fromRows, toRows);

    /// <summary>
    /// True when every node of the segment reading <paramref name="value"/> (or a view of it) is a GEMM that takes the norm-written q8_1
    /// rows (<see cref="AddQ8CopyOutput"/>) for all steps from <paramref name="fromRows"/> rows on (where the norm writes them), and the value
    /// is not a segment output: the norm then need not write the f32 rows for those steps (#1778). Readers of the value's other copies do
    /// not count here: they may convert the steps their copy is not written for from the f32 rows.
    /// </summary>
    private bool ReadersUseNormQ8Copy(Value value, long fromRows) => ReadersTakeCopy(_normQ8Readers, value, fromRows, long.MaxValue);

    private bool ReadersTakeCopy(Dictionary<Value, List<(Node[] Nodes, long MinRows, long MaxRows, long RowsMax)>> copyReaders, Value value, long fromRows, long toRows)
    {
        // Collected input statistics read the f32 rows of every product input (launches without a node of their own).
        if (_opt.MatMulInputStatistics is not null || _seg.Outputs.Any(o => RootOf(o) == value) || !copyReaders.TryGetValue(value, out var readers))
        {
            return false;
        }

        // The segment's nodes reading the value (a node per input reading it: the check is the same each time).
        foreach (var (node, _, _) in ReadersOfRoot(value))
        {
            // A reshape viewing the value (its output shares the root) reads nothing itself.
            if (node.Op.Name == "Reshape" && RootOf(node.Output) == value)
            {
                continue;
            }

            if (!readers.Any(r => r.Nodes.Contains(node) && r.MinRows <= fromRows && r.MaxRows >= Math.Min(r.RowsMax, toRows)))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// The smallest step row count from <paramref name="fromRows"/> on (up to <paramref name="toRows"/>) from which every reader of
    /// <paramref name="value"/> takes its norm-written copy (<see cref="ReadersUseCopy"/> for those steps), else <see cref="long.MaxValue"/>:
    /// a reader may take the copy only from its own first row count on and read the f32 rows below (e.g. the split-f16 GEMM above the
    /// two-tile <c>matvec_mma</c>, #1384), so the norm skips its f32 rows from there.
    /// </summary>
    private long ReadersUseCopyFrom(Value value, long fromRows, long toRows = long.MaxValue)
    {
        if (!_copyReaders.TryGetValue(value, out var readers))
        {
            return long.MaxValue;
        }

        foreach (long from in readers.Select(r => r.MinRows).Append(fromRows).Where(m => m >= fromRows && m <= toRows).Distinct().Order())
        {
            if (ReadersUseCopy(value, from, toRows))
            {
                return from;
            }
        }

        return long.MaxValue;
    }

    /// <summary>
    /// The norm-written f16 copy of <paramref name="root"/> (as f16 rows of <paramref name="k"/> values) and the largest step
    /// the norm writes it for, when it serves a conversion of x (the root's own dense rows) for steps from
    /// <paramref name="minRows"/> rows; else null.
    /// </summary>
    private (TensorRef Copy, long MaxRows, Func<long, bool>? Written, long? RangeScales)? NormHalfCopy(Value root, TensorRef x, long xStride, long k, long minRows)
    {
        if (!_halfCopies.TryGetValue(root, out var copy) || (copy.Written is null && minRows < copy.MinRows) || xStride != k || copy.Half.Shape[^1] != k
            || x.ByteOffset != Ref(root).ByteOffset)
        {
            return null;
        }

        long rows = copy.Half.Shape.Aggregate(1L, (a, d) => a * d) / k;
        long[] shape = [rows, 2 * k];
        return (new TensorRef(_arena, copy.Half.ByteOffset, DataType.U8, shape, TensorRef.DenseStrides(shape), copy.Half.Symbol), copy.MaxRows, copy.Written,
            copy.RangeScales);
    }

    /// <summary>
    /// An f16 copy of <paramref name="value"/> (the output <paramref name="y"/> of a launch about to be emitted) for that launch to
    /// write for the step row counts where <paramref name="written"/> holds (other steps convert into it); null unless a
    /// tensor-core matmul over non-f32 weights reads the value as x (see <see cref="AddHalfCopyOutputs"/>). With <paramref name="bounded"/>
    /// (the producer's values are known to lie in f16's range, e.g. attention's convex combinations of f16 V rows, #1748) the copy is plain
    /// f16 rows like a norm's, without range scales, flags or a fixup. A second producer of the same value (the dual K-quant decode GEMM at
    /// decode steps, the dual gemm_cm2 at prompt steps, #2056) writes the same copy at its own steps: its <paramref name="written"/> steps
    /// join the first producer's.
    /// </summary>
    private TensorRef? ProducerHalfCopy(Value value, TensorRef y, Func<long, bool> written, bool bounded = false)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (!DiagnosticSwitches.NormHalfCopy || value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena
            || k % 8 != 0 || RootOf(value) != value || !HalfMatMulRoots().Contains(value))
        {
            return null;
        }

        if (_halfCopies.TryGetValue(value, out var existing))
        {
            // Only another producer's copy of the same rows and form (a norm's copy, or one some reader already took, stays as it is).
            bool sameForm = existing.RangeScales is null == (bounded || !DiagnosticSwitches.F16RangeGuard);
            if (!_producerHalfCopies.Contains(value) || existing.Written is not { } before || existing.Half.Shape[^1] != k || !sameForm
                || _copyReaders.ContainsKey(value) || existing.Half.Symbol != y.Symbol)
            {
                return null;
            }

            _halfCopies[value] = existing with { Written = r => before(r) || written(r) };
            return existing.Half;
        }

        // A row-ranged copy: the producer flags the rows that reach 2^15 and f16_range_fixup completes them (see EmitRangeFixup).
        bool ranged = DiagnosticSwitches.F16RangeGuard && !bounded;
        var allocation = new object();
        long elements = y.Shape.Aggregate(1L, (a, d) => a * d);
        long rows = elements / k;
        long[] shape = ranged ? [rows + RangeScaleRows(rows, k), k] : [rows, k];
        long offset = _alloc.Allocate(allocation, DataType.F16.ByteSize(shape[0] * k));
        var half = new TensorRef(_arena, offset, DataType.F16, shape, TensorRef.DenseStrides(shape), y.Symbol);
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        _producerHalfCopies.Add(value);
        if (!ranged)
        {
            _halfCopies[value] = (half, 0, long.MaxValue, written, null);
            return half;
        }

        _halfCopies[value] = (half, 0, long.MaxValue, written, rows * k * 2);
        _rangeScales[half] = rows * k * 2;
        return half;
    }

    /// <summary>
    /// The f16 copy of LayerNorm output <paramref name="value"/> (dense f32 rows <paramref name="y"/>) that the workgroup LayerNorm writes for
    /// its readers (#1708: an encoder's q / k / v and up projections; before, each converted the norm's f32 rows with <c>to_f16_ranged</c>),
    /// and the step row counts it writes it for: where every reader is an f16 tensor-core GEMM (<see cref="PrefillCopyCode(Value, long)"/>),
    /// from <see cref="NormCopyPrefillMinRows"/> rows up to <paramref name="maxRows"/>. The norm has the whole row, so it writes the row-ranged
    /// copy complete (scaled rows and scale words, bit-identical to <c>to_f16_ranged</c>), without flags or a fixup launch. Null when it does not apply.
    /// </summary>
    private (TensorRef Copy, Func<long, bool> Written, long MaxRows)? LayerNormHalfCopy(Value value, TensorRef y, long maxRows)
    {
        long k = y.Shape.Length == 0 ? 0 : y.Shape[^1];
        if (!DiagnosticSwitches.LayerNormHalfCopy || !DiagnosticSwitches.NormHalfCopy || !NormCopyDevice
            || PrefillCopyCode(value, k) is not { Code: ActivationCode.F16 } code)
        {
            return null;
        }

        long from = NormCopyPrefillMinRows;
        long to = Math.Min(code.MaxRows, maxRows);
        if (to < from)
        {
            return null;
        }

        Func<long, bool> written = rows => rows >= from && rows <= to;
        return ProducerHalfCopy(value, y, written) is { } half ? (half, written, to) : null;
    }

    /// <summary>Rows of <paramref name="k"/> halves after <paramref name="rows"/> f16 rows that hold their range scale words (4 bytes each).</summary>
    private static long RangeScaleRows(long rows, long k) => ((4 * rows) + (2 * k) - 1) / (2 * k);

    /// <summary>
    /// <paramref name="macros"/> with <c>X_RS</c> (the byte offset of the per-row scale words) when <paramref name="activations"/> is a
    /// row-ranged f16 copy (see <see cref="_rangeScales"/>).
    /// </summary>
    private Dictionary<string, string> WithRangeScales(Dictionary<string, string> macros, TensorRef activations)
    {
        if (_rangeScales.TryGetValue(activations, out long offset))
        {
            macros["X_RS"] = offset.ToString(System.Globalization.CultureInfo.InvariantCulture) + "ull";
        }

        return macros;
    }

    /// <summary>Zero-initialized per-row flags of the producers of row-ranged copies (see <see cref="EmitRangeFixup(string, Node[], TensorRef, TensorRef, TensorRef, long, TensorRef, long, Func{Bindings, bool})"/>); every fixup leaves them zero.</summary>
    private BufferDecl? _rangeFlags;

    /// <summary>
    /// The flags (u32 per row, at least <paramref name="rows"/>) that a launch writing a row-ranged f16 copy unscaled raises for
    /// rows reaching 2^15. One buffer serves every such launch: each is followed by its fixup, which clears them.
    /// </summary>
    private TensorRef RangeFlags(long rows)
    {
        long bytes = Math.Max(16, rows * 4);
        if (_rangeFlags is null || _rangeFlags.Bytes < bytes)
        {
            _rangeFlags = NewBuffer(BufferKind.Weight, "const:f16-range-flags", bytes, init: new byte[bytes]);
        }

        return new TensorRef(_rangeFlags, 0, DataType.U32, [bytes / 4], [1], null);
    }

    /// <summary>
    /// The launch after one that wrote the row-ranged f16 copy <paramref name="half"/> of the f32 rows <paramref name="y"/>
    /// (<paramref name="k"/> values) unscaled while flagging rows in <paramref name="flags"/>: the flagged rows are converted again
    /// with their range scale, every row gets its scale word and the flags are cleared (<c>f16_range_fixup</c>). Runs where
    /// <paramref name="when"/> holds; nearly free otherwise (a flag read per row).
    /// </summary>
    private void EmitRangeFixup(string label, Node[] nodes, TensorRef y, TensorRef half, TensorRef flags, long k, TensorRef x, long rowsPerLead,
        Func<Bindings, bool> when)
        => EmitRangeFixup(label, nodes, y, half, flags, k, b => Rows(b, x) * rowsPerLead, TokenArg(x, rowsPerLead), when, fromHalf: false);

    /// <summary>
    /// <see cref="EmitRangeFixup(string, Node[], TensorRef, TensorRef, TensorRef, long, TensorRef, long, Func{Bindings, bool})"/> for
    /// <paramref name="rows"/> rows (kernel argument <paramref name="rowArg"/>); with <paramref name="fromHalf"/> the flagged rows are
    /// scaled from their f16 values except those reaching 2^15, which come from y (a row norm's ranged copy, whose f32 rows may be left
    /// out, see <see cref="RowNormKernelSource.RangedHalfOutputs"/>).
    /// </summary>
    private void EmitRangeFixup(string label, Node[] nodes, TensorRef y, TensorRef half, TensorRef flags, long k, Func<Bindings, long> rows, KernelArg rowArg,
        Func<Bindings, bool> when, bool fromHalf)
    {
        var macros = AlignConversion(Macros(("K", k), ("Y_RS", _rangeScales[half] + "ull")), y, k, half, k);
        if (fromHalf)
        {
            macros["FIXUP_FROM_HALF"] = "1";
        }

        var kernel = Lib("data.slang", "f16_range_fixup", macros);
        Emit($"{label} f16 range", nodes,
            [new KernelVariant(when, kernel, b => new Grid((uint)rows(b)))],
            [Pointer(y), Pointer(half), Pointer(flags), rowArg],
            [y, half, flags], [half, flags]);
    }

    /// <summary>
    /// The type a matmul reads weight <paramref name="w"/> as: its lowered reference's (repacked formats such as Q8_0R decide the GEMM), or
    /// before the weight is bound (the readers of a producer lowered earlier) the type <see cref="ChooseRepack"/> will give it: Q8_0 rows
    /// of a multiple of <see cref="Q8_0SplitMinK"/> values become Q8_0R (#1702: predicted as Q8_0, every Q8_0 reader looked like an f16
    /// GEMM reader, so its producers wrote f16 copies the int8 GEMMs never read), Q4Z_G32 matrices of <see cref="CompactQ4zWeight"/>
    /// Q4Z_G32C; else the graph's type.
    /// </summary>
    private DataType ReaderWeightType(Value w)
    {
        if (_refs.TryGetValue(w, out var stored))
        {
            return stored.Type;
        }

        var weight = w.Kind == ValueKind.Weight && w.Weight is { } info ? SymmetricBlockWeight(info) : null;
        bool q8Split = weight is not null && weight.Type == DataType.Q8_0 && !DiagnosticSwitches.NoWeightRepack
                       && !_opt.Compile.StreamWeights && weight.Shape.Rank >= 1 && !weight.Shape[-1].IsSymbolic && weight.Shape[-1].Fixed % Q8_0SplitMinK == 0;
        if (q8Split)
        {
            return ShaderTypes.Q8_0R;
        }

        // Q4Z_G32 matrices only MatMuls read take the compact blocks (#2344).
        return weight is not null && !_opt.Compile.StreamWeights && CompactQ4zWeight(w, weight) ? ShaderTypes.Q4Z_G32C : w.Type;
    }

    private HashSet<Value> HalfMatMulRoots()
    {
        if (_halfMatMulRoots is null)
        {
            _halfMatMulRoots = [];
            foreach (var node in _seg.Nodes)
            {
                if (node.Op.Name == "MatMul" && node.Inputs.Length > 1 && node.Inputs[1].Type != DataType.F32
                    && !FullPrecisionWeights(node.Inputs[1].Type))
                {
                    _halfMatMulRoots.Add(RootOf(node.Inputs[0]));
                }

                // Codebook products read x on the f16 GEMMs of their decoded panels (#635).
                if (CodebookPanelReader(node, long.MaxValue))
                {
                    _halfMatMulRoots.Add(RootOf(node.Inputs[0]));
                }
            }
        }

        return _halfMatMulRoots;
    }
}
