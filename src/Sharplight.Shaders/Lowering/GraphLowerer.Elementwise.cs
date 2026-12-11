using System.Text;
using Sharplight.Runtime;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    // ---- elementwise codegen -----------------------------------------------------------------
    private void EmitCopy(TensorRef src, TensorRef dst, string name, IEnumerable<Node>? nodes = null)
    {
        if (TryEmitTiledTranspose(src, dst, name, nodes ?? []))
        {
            return;
        }

        if (src.Type == dst.Type && src.Type != DataType.F32)
        {
            EmitRawCopy(src, dst, name, nodes ?? []);
            return;
        }

        if (dst.Type != DataType.F32)
        {
            throw new NotSupportedException($"copy {src.Type} → {dst.Type}");
        }

        EmitElementwiseKernel(name, nodes ?? [], dst.Shape, dst.Symbol, [src], [(dst, IsIntLocal(src.Type) ? "float(a0)" : "a0")], []);
    }

    /// <summary>
    /// Lowers a fused elementwise group (optionally with a row norm of one of its outputs after it, or of one of its
    /// inputs before it) into one generated kernel.
    /// </summary>
    /// <param name="group">The group's nodes.</param>
    /// <param name="outputs">The group's values stored by the kernel.</param>
    /// <param name="normTail">The row norm after the group.</param>
    /// <param name="normHead">The row norm before the group.</param>
    /// <param name="storedBy">
    /// For a group of one Add with <paramref name="normTail"/> (#1149, <see cref="LowerResidualMatMul"/>): the batches whose Add output the
    /// producing GEMM already stored; those run the norm's stored form (<see cref="RowNormStoredForm"/>) over that output.
    /// </param>
    /// <param name="int8Codes">
    /// A value of the group that only int8 convolutions read besides the group, stored only in their int8 channels-last form (#1722,
    /// <see cref="LowerConvInt8WithCodes"/>: an int8 convolution's codes epilogue for the batches where the convolution splits K).
    /// </param>
    /// <param name="poolHead">
    /// A max pool whose output only the group reads (<see cref="LoweringUnit.PoolHead"/>, #1735): the int8 store's kernel takes the window
    /// maxima from the pool's input itself; where that kernel does not apply, the pool runs first as its own launch.
    /// </param>
    private void LowerElementwise(List<Node> group, List<Value> outputs, Node? normTail = null, Node? normHead = null, Func<Bindings, bool>? storedBy = null,
        Value? int8Codes = null, Node? poolHead = null)
    {
        var shapeValue = group[0].Output.Shape;
        var inputs = new List<TensorRef>();
        var inputIndex = new Dictionary<Value, int>();
        var statements = new List<string>();
        var names = new Dictionary<Value, string>();
        var shape = BoundShape(shapeValue);
        var loads = new Dictionary<int, string?>();
        var intLocals = new HashSet<string>(StringComparer.Ordinal);
        SlotSumSource? slotSum = null;
        string? slotSumStatement = null, plainStatement = null, bf16SlotSumStatement = null;
        // A folded pool reads the codes' int8 channels-last form (#1735; staged when their producer did not store it), else its f32 input.
        var poolX = poolHead is null ? null
            : _int8Pools.Contains(poolHead) ? ConvInt8Input(poolHead, poolHead.Inputs[0].Shape[1].Fixed) : Ref(poolHead.Inputs[0]);
        if (poolX is not null && poolX.Type != DataType.F32 && !_int8Pools.Contains(poolHead!))
        {
            LowerPool(poolHead!);
            poolHead = null;
        }

        var inlineLoads = new Dictionary<int, string>();

        int Input(Value v)
        {
            if (!inputIndex.TryGetValue(v, out int index))
            {
                index = inputs.Count;
                inputs.Add(Ref(v));
                inputIndex[v] = index;
            }

            return index;
        }

        string Operand(Value v)
        {
            if (names.TryGetValue(v, out var existing))
            {
                return existing;
            }

            if (poolHead is not null && v == poolHead.Output)
            {
                // The pool's window maximum, taken from its input in the int8 store's kernel (#1735).
                int pooled = inputs.Count;
                inputs.Add(poolX!);
                inlineLoads[pooled] = PoolWindowMax(poolHead, poolX!, pooled);
                return names[v] = "a" + pooled;
            }

            if (_foldedGathers.TryGetValue(v, out var gather))
            {
                // Row gather read in place: table[index(d0..dq-1), dq]; the index input itself is only addressed.
                int table = Input(gather.Inputs[0]);
                int indices = Input(gather.Inputs[1]);
                loads.TryAdd(indices, null);
                var local = "g" + table + "_" + indices;
                statements.Add($"float {local} = {RowGatherLoad(inputs[table], table, inputs[indices], indices)};");
                return names[v] = local;
            }

            if (normTail is not null && normHead is null && slotSum is null && _slotSums.TryGetValue(v, out var slots) && slots is not null)
            {
                // A routed expert sum: read from its launch's output, or the slots' rows summed here, in its launch's order.
                slotSum = slots;
                int routed = Input(v);
                int first = inputs.Count;
                inputs.AddRange(slots.Slots);
                var local = "rs" + routed;
                plainStatement = $"float {local} = a{routed};";
                slotSumStatement = $"float {local} = {string.Join(" + ", slots.Slots.Select((_, s) => "a" + (first + s)))};";
                if (slots.Bf16Slots is { } rows16)
                {
                    // The batches whose slot rows are bf16 (#1354): the same sum in the same order over those rows.
                    int first16 = inputs.Count;
                    inputs.AddRange(rows16);
                    bf16SlotSumStatement = $"float {local} = {string.Join(" + ", rows16.Select((_, s) => "a" + (first16 + s)))};";
                }

                statements.Add(plainStatement);
                return names[v] = local;
            }

            var name = names[v] = "a" + Input(v);
            if (IsIntLocal(v.Type))
            {
                intLocals.Add(name);
            }

            return name;
        }

        string? headInput = null;
        if (normHead is not null)
        {
            headInput = Operand(normHead.Inputs[0]);
            names[normHead.Output] = normTail is null ? "nrm" : "nrmh";
        }

        foreach (var node in group)
        {
            var args = node.Inputs.Select(Operand).ToArray();
            var (expression, isInt) = TypedOpExpr(node, args, [.. args.Select(intLocals.Contains)]);
            var local = "v" + statements.Count;
            statements.Add($"{(isInt ? "int" : "float")} {local} = {expression};");
            names[node.Output] = local;
            if (isInt)
            {
                intLocals.Add(local);
            }
        }

        string Stored(Value o)
        {
            string local = names[o];
            bool isInt = intLocals.Contains(local);
            return IsIntLocal(o.Type) == isInt ? local : isInt ? $"float({local})" : $"int({local})";
        }

        // #1837: the f16 operand rows of a tensor-operation RelativeAttention (qc / qp, a matmul's separate bias), stored instead of f32 rows.
        var relativeRows = normTail is null && normHead is null && poolHead is null && int8Codes is null && storedBy is null && loads.Count == 0 && intLocals.Count == 0
            ? PlaceRelativeAttentionOperands(outputs) : null;
        var outs = outputs.Select(o => (relativeRows is not null && relativeRows.TryGetValue(o, out var rows) ? rows : Produce(o), Stored(o))).ToList();
        var label = string.Join(",", group.Select(g => g.Op.Name));
        if (normTail is not null)
        {
            TensorRef? weight = normTail.Inputs.Length > 1 ? Ref(normTail.Inputs[1]) : null;
            RowNormHead? head = normHead is null ? null
                : new RowNormHead(headInput!, normHead.Inputs.Length > 1 ? Ref(normHead.Inputs[1]) : null, normHead.Op.Name == "RmsNorm" ? 0 : 1,
                    normHead.Attributes.Get<float>("eps"));
            string prefix = normHead is null ? "" : normHead.Op.Name + "+";
            RowNormStoredForm? stored = null;
            if (storedBy is not null)
            {
                if (group is not [{ Op.Name: "Add" } add] || normHead is not null || slotSum is not null || loads.Count > 0)
                {
                    throw new InvalidOperationException("The stored form of a fused row norm is for a group of one Add.");
                }

                // The Add's output as one more input: read in the stored batches (its operands are not), not read in the others.
                int storedInput = inputs.Count;
                inputs.Add(Ref(add.Output));
                var operandLoads = Enumerable.Range(0, storedInput).ToDictionary(i => i, _ => "0.0");
                stored = new RowNormStoredForm([$"float {names[add.Output]} = a{storedInput};"], operandLoads,
                    new Dictionary<int, string> { [storedInput] = "0.0" }, storedBy);
            }

            Node[] launchNodes = [.. normHead is null ? [] : new[] { normHead }, .. group, normTail];
            var bf16Inputs = Bf16NormInputs(inputIndex, inputs, shape);
            NoteBf16NormReaders(launchNodes, inputIndex, bf16Inputs);
            if (stored is not null && _bf16Planes.TryGetValue(group[0].Output, out var sumPlane) && sumPlane.Readers is { } sumReaders && sumReaders.Remove(normTail))
            {
                // #1483: the stored sum is a bf16 plane from the GEMM store's rows on, the rows the stored form serves.
                bf16Inputs[inputs.Count - 1] = sumPlane.MinRows;
                sumPlane.Read = true;
            }

            EmitRowNormKernel($"{prefix}fused[{label}]+{normTail.Op.Name}", launchNodes, shape,
                shapeValue.Symbol, inputs, preStmts: statements, normExpr: names[normTail.Inputs[0]], pass1Outputs: outs, postStmts: [],
                pass2Outputs: [(Produce(normTail.Output), "nrm")], weight, normTail.Op.Name == "RmsNorm" ? 0 : 1, normTail.Attributes.Get<float>("eps"), [normTail.Output],
                head, SlotSumAlternatives(slotSum, statements, plainStatement, slotSumStatement, bf16SlotSumStatement), bf16Inputs,
                stored: stored);
            return;
        }

        if (normHead is not null)
        {
            TensorRef? weight = normHead.Inputs.Length > 1 ? AsDenseF32(Ref(normHead.Inputs[1]), "ln-w") : null;
            TensorRef? bias = normHead.Op.Name == "LayerNorm" && normHead.Inputs.Length > 2 ? AsDenseF32(Ref(normHead.Inputs[2]), "ln-b") : null;
            int mode = normHead.Op.Name switch { "RmsNorm" => 0, "LayerNorm" => RowNormKernelSource.LayerNormMode, _ => 1 };
            EmitRowNormKernel($"{normHead.Op.Name}+fused[{label}]", [normHead, .. group], shape, shapeValue.Symbol,
                inputs, preStmts: [], normExpr: headInput!, pass1Outputs: [], postStmts: statements,
                pass2Outputs: outs, weight, mode, normHead.Attributes.Get<float>("eps"), [.. outputs],
                bf16Inputs: Bf16NormInputs(inputIndex, inputs, shape), bias: bias);
            return;
        }

        // #1148: a group whose output quantized GEMMs read at prefill sizes writes their activations itself, in the row form.
        if (int8Codes is null && loads.Count == 0 && intLocals.Count == 0 && ElementwiseRowCopies(outputs, outs, shape))
        {
            var rowLoads = ElementwiseBf16Loads(group, inputs, inputIndex, shape, shape[^1]).ToDictionary(l => l.Key, l => l.Value!);
            EmitRowNormKernel($"fused[{label}]", group, shape, shapeValue.Symbol, inputs, preStmts: [], normExpr: "0", pass1Outputs: [],
                postStmts: statements, pass2Outputs: outs, w: null, RowNormKernelSource.NoNorm, 0f, [.. outputs], customLoads: rowLoads);
            return;
        }

        // Inputs a matmul stores as bf16 planes at prefill sizes (#1373): their own loads, in a launch of its own (p.n tells the step).
        var bf16Loads = ElementwiseBf16Loads(group, inputs, inputIndex, shape);

        // #1722: the codes int8 convolutions read, also stored in their int8 channels-last form; #1931: the folded pool's output where it
        // is itself those codes (the window maximum stored as it is).
        var codes = int8Codes ?? (poolHead is not null && _int8ConvInputs.ContainsKey(poolHead.Output) ? poolHead.Output : null);
        if (loads.Count == 0 && bf16Loads.Count == 0 && intLocals.Count == 0
            && TryLowerElementwiseInt8(poolHead is null ? $"fused[{label}]" : $"Pool+fused[{label}]", group, shape, shapeValue.Symbol, inputs, outputs, outs,
                statements, codes is null ? null : (codes, Stored(codes)), inlineLoads, poolHead))
        {
            return;
        }

        if (poolHead is not null && _int8Pools.Contains(poolHead))
        {
            throw new InvalidOperationException($"Pool+fused[{label}]: the pool of int8 codes has no int8 store.");
        }

        if (poolHead is not null)
        {
            // The int8 store does not apply: the pool runs first and the group reads its output.
            LowerPool(poolHead);
            LowerElementwise(group, outputs, normTail, normHead, storedBy, int8Codes);
            return;
        }

        if (int8Codes is not null)
        {
            throw new InvalidOperationException($"fused[{label}]: the int8 form of {int8Codes.Name} has no elementwise store.");
        }

        foreach (var (i, load) in bf16Loads)
        {
            loads[i] = load;
        }

        EmitElementwiseKernel($"fused[{label}]", group, shape, shapeValue.Symbol, inputs, outs, statements, loads, batchable: bf16Loads.Count == 0);
    }

    /// <summary>
    /// Whether a fused elementwise group without a row norm (<paramref name="outputs"/>, stored to <paramref name="refs"/>, over
    /// <paramref name="shape"/>) takes the row form of <see cref="EmitRowNormKernel"/> without a norm (<see cref="RowNormKernelSource.NoNorm"/>),
    /// so that it writes the activations of the GEMMs reading an output at prefill sizes as a row norm does (#1148): the E4M3 rows of fp8
    /// GEMMs (<see cref="AddFp8CopyOutput"/>, a 128-value block maximum per scale, hence one workgroup or subgroup per row) or the
    /// row-ranged f16 copy of f16 tensor-core GEMMs (<see cref="AddHalfCopyOutputs"/>; the group's value is unbounded), also through
    /// reshapes that join several rows into one of the GEMM's (a gated attention layer's [T, heads, D] attn · sigmoid(gate) before its output
    /// projection). The row form then leaves out the f32 rows where every reader takes the copy. Other groups keep the one-value-per-thread form.
    /// <c>SHARPLIGHT_ELEMENTWISE_COPY=0</c> disables it.
    /// </summary>
    private bool ElementwiseRowCopies(List<Value> outputs, List<(TensorRef Ref, string Expr)> refs, long[] shape)
    {
        // Only a launch of its own at every step: a matmul's separate epilogue (_launchCondition) runs only for the steps its GEMM
        // does not serve, so the copy would be missing at the others.
        if (!DiagnosticSwitches.ElementwiseCopy || !DiagnosticSwitches.NormPrefillCopy || _launchCondition is not null || shape.Length < 2 || shape[^1] == 0)
        {
            return false;
        }

        long k = shape[^1];
        bool fp8Device = _opt.Has(DeviceFeatures.SubgroupOps) && _opt.SubgroupSize == 32 && k % 128 == 0 && k * 4 + 1024 <= _opt.MaxSharedMemory;
        bool f16Device = DiagnosticSwitches.NormHalfCopy && DiagnosticSwitches.F16RangeGuard && k % 8 == 0;
        for (int i = 0; i < outputs.Count; i++)
        {
            var value = outputs[i];
            var y = refs[i].Ref;
            if (value.Type != DataType.F32 || y.Type != DataType.F32 || !y.IsDense || y.Buffer != _arena || RootOf(value) != value)
            {
                continue;
            }

            // The int8 codes of a static quantization: the row form writes their GEMMs' q8_1 rows (#1702).
            if (IntegerQ8CopyFrom(value, y) is not null)
            {
                return true;
            }

            if (PrefillCopyCode(value, k) is { } direct)
            {
                if ((direct.Code == ActivationCode.Fp8 || MixedPrefillReaders(value, k)) ? fp8Device : direct.Code == ActivationCode.F16 && f16Device && HalfMatMulRoots().Contains(value))
                {
                    return true;
                }

                continue;
            }

            if (DiagnosticSwitches.NormGroupedCopy && PrefillCopyCode(value, k, throughReshapes: true) is { } grouped && grouped.ReaderK != k)
            {
                long perLead = y.Shape.Skip(1).Aggregate(1L, (a, d) => a * d);
                if ((grouped.Code == ActivationCode.Fp8 && fp8Device && grouped.ReaderK % 128 == 0)
                    || (grouped.Code == ActivationCode.F16 && f16Device && HalfMatMulRoots().Contains(value) && perLead % grouped.ReaderK == 0))
                {
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>
    /// The statement lists of a row norm group that sums a routed expert sum's slots in place (<paramref name="slotSum"/>), each with the
    /// batches it serves, first match first: the bf16 slot rows (#1354), then the f32 ones; null without a slot sum (the plain statements
    /// read the sum's own output).
    /// </summary>
    private static List<(List<string> PreStatements, Func<Bindings, bool> Serves)>? SlotSumAlternatives(SlotSumSource? slotSum, List<string> statements,
        string? plainStatement, string? slotSumStatement, string? bf16SlotSumStatement)
    {
        if (slotSum is null)
        {
            return null;
        }

        List<string> Replaced(string statement) => [.. statements.Select(s => s == plainStatement ? statement : s)];
        var alternatives = new List<(List<string>, Func<Bindings, bool>)>();
        if (bf16SlotSumStatement is not null && slotSum.Bf16 is { } bf16)
        {
            alternatives.Add((Replaced(bf16SlotSumStatement), bf16));
        }

        alternatives.Add((Replaced(slotSumStatement!), slotSum.Serves));
        return alternatives;
    }

    /// <summary>
    /// Slang expression of a row gather's element at coordinates d0..dq of its output: row index(d0..dq-1) of the [rows, N]
    /// table (negative indices wrap, out-of-range ones clamp, as in <c>gather_axis</c>), column dq.
    /// </summary>
    private static string RowGatherLoad(TensorRef table, int tableInput, TensorRef indices, int indicesInput)
    {
        int q = indices.Rank;
        string raw = $"int(p.in{indicesInput}[{Lin(indices, [.. Enumerable.Range(0, q).Select(Dn)])}])";
        long rows = table.Shape[0];
        string row = $"uint(clamp({raw} < 0 ? {raw} + {rows} : {raw}, 0, {rows - 1}))";
        string element = $"p.in{tableInput}[{Lin(table, [row, Dn(q)])}]";
        return table.Type == DataType.F16 ? $"h2f({element})" : table.Type == DataType.BF16 ? $"bf2f({element})" : element;
    }

    /// <summary>Threads per workgroup of the fused row norms (<c>SHARPLIGHT_NORM_THREADS</c>, default 256).</summary>
    private static int RowNormThreads => DiagnosticSwitches.RowNormThreads ?? 256;

    /// <summary>
    /// Threads per workgroup of the fused row norm of <paramref name="rowLength"/>-value rows at prefill sizes: <see cref="RowNormThreads"/>,
    /// halved down to 64 while that leaves at least two values per thread (#1117: the per-head gated RmsNorm of a gated DeltaNet layer,
    /// 128-value rows, RTX 4090 at 2,048 x 16 rows: 48 µs on 256 threads, 38 on 128, 36 on 64).
    /// </summary>
    private static int RowNormThreadsFor(long rowLength)
    {
        int threads = RowNormThreads;
        while (DiagnosticSwitches.RowNormThreads is null && threads > 64 && rowLength < 2L * threads)
        {
            threads /= 2;
        }

        return threads;
    }

    /// <summary>
    /// Rows per workgroup of the fused row norm of <paramref name="rowLength"/>-value rows in the subgroup-row layout
    /// (<see cref="RowNormKernelSource.SubgroupRows"/>: a 32-lane subgroup per row, no barriers), or 0 for one workgroup per row. Used at
    /// every row count (so the per-row sums do not change with the batch) where the target compiles CUDA C++ (32-lane subgroups) for rows
    /// of up to 256 values, a multiple of 32 (of 128 with an E4M3 copy), without q8_1 or FP4 copies (#1215: the per-head gated RmsNorm of a gated
    /// DeltaNet layer, 128-value rows; <c>SHARPLIGHT_NORM_SUBGROUP_ROWS</c>). An explicit <c>SHARPLIGHT_NORM_THREADS</c> keeps the old layout.
    /// </summary>
    private int RowNormSubgroupRows(long rowLength, bool fp8Copy, bool otherCopy)
    {
        int rows = DiagnosticSwitches.RowNormSubgroupRows ?? 4;
        bool fits = rowLength % (fp8Copy ? 128 : 32) == 0 && rowLength <= RowNormKernelSource.MaxSubgroupRowLength && !otherCopy;
        return rows > 0 && fits && DiagnosticSwitches.RowNormThreads is null && _opt.Has(DeviceFeatures.SubgroupOps) && _compiler.CompilesCuda(_opt.Target)
            ? Math.Min(rows, 32)
            : 0;
    }

    /// <summary>
    /// Threads per workgroup of the fused row norm of <paramref name="rowLength"/>-value rows with an E4M3 copy (<paramref name="fp8Copy"/>)
    /// in the one-workgroup-per-row form (no subgroup rows, no wide workgroups), or 0 for <see cref="RowNormThreadsFor"/>: the copy's
    /// quantization codes four values (a quad) per thread and round, so a row whose quads leave the last round of the usual workgroup
    /// partly idle takes a thread per quad instead and codes in one round (#2436: 2560-value rows, 640 quads, 2.5 rounds on 256 threads →
    /// 640 threads; RTX 4090, Gemma 4 E4B FP8 64-row decode step -0.04-0.06 ms, 16 rows unchanged, docs/benchmarks/2436.md). Where the target
    /// compiles CUDA C++, for 257 to 1024 quads, a multiple of 32; <c>SHARPLIGHT_NORM_FP8_THREADS=n</c> takes n threads where they divide
    /// the quads (0: none). One form at every row count, so a row's norm does not change with the step (another sum order than the
    /// 256-thread form).
    /// </summary>
    private int RowNormFp8Threads(long rowLength, bool fp8Copy, int subgroupRows, int wideThreads)
    {
        long quads = rowLength / 4;
        int usual = RowNormThreadsFor(rowLength);
        long threads = DiagnosticSwitches.RowNormFp8Threads ?? (quads % usual != 0 && quads > usual ? quads : 0);
        return fp8Copy && subgroupRows == 0 && wideThreads == 0 && threads > 0 && threads % 32 == 0 && threads <= 1024 && rowLength % 4 == 0
            && quads % threads == 0 && DiagnosticSwitches.RowNormThreads is null && _compiler.CompilesCuda(_opt.Target)
            ? (int)threads
            : 0;
    }

    /// <summary>
    /// Threads per workgroup of the fused row norm of <paramref name="rowLength"/>-value rows for steps whose rows fit in one wave
    /// (one workgroup per row, so a decode step leaves most of each SM idle and the row's latency is the launch's time), or 0 for the
    /// <see cref="RowNormThreads"/> workgroups at every step: 1024 threads (four or more values each) for rows of 4096 values and
    /// more where the target compiles CUDA C++ (every CUDA device runs 1024-thread blocks; Vulkan guarantees 256 invocations).
    /// RTX PRO 4500, Qwen3-8B-FP8 64-sequence decode step (BatchBench <c>--text</c>, GPU ms, two alternated runs): 15.73 / 15.73 →
    /// 15.55 / 15.53; gpt-oss-20b's 2880-value rows: unchanged at 1024 threads, so they keep 256.
    /// </summary>
    private int RowNormWideThreads(long rowLength)
        => DiagnosticSwitches.RowNormThreads is null && DiagnosticSwitches.RowNormWide && rowLength >= 4096 && _compiler.CompilesCuda(_opt.Target) ? 1024 : 0;

    /// <summary>
    /// Row normalization over the innermost axis fused with elementwise work before and/or after it (see
    /// <see cref="RowNormKernelSource"/> for the two-pass scheme), launched with one workgroup per row.
    /// </summary>
    private void EmitRowNormKernel(string name, IEnumerable<Node> nodes, long[] shape, string? symbol, List<TensorRef> inputs,
        List<string> preStmts, string normExpr, List<(TensorRef Ref, string Expr)> pass1Outputs, List<string> postStmts,
        List<(TensorRef Ref, string Expr)> pass2Outputs, TensorRef? w, int mode, float eps, IReadOnlyList<Value>? pass2Values = null, RowNormHead? head = null,
        List<(List<string> PreStatements, Func<Bindings, bool> Serves)>? alternatives = null, IReadOnlyDictionary<int, long>? bf16Inputs = null,
        IReadOnlyDictionary<int, string>? customLoads = null, RowNormStoredForm? stored = null, TensorRef? bias = null)
    {
        pass2Outputs = [.. pass2Outputs];
        int valueOutputs = pass2Outputs.Count;
        var guards = new Dictionary<int, string>();
        var prefill = new List<Value>();
        var rangedCopies = new List<RangedNormCopy>();
        var completeCopies = AddCompleteHalfCopyOutputs(pass2Values, pass2Outputs, shape[^1]);
        AddHalfCopyOutputs(pass2Values, pass2Outputs, guards, prefill, rangedCopies);
        var fp8Copy = AddFp8CopyOutput(pass2Values, pass2Outputs, valueOutputs, prefill);
        int? fp8Output = fp8Copy?.Index;
        long fp8Group = fp8Copy?.Group ?? 1;
        long prefillRows = NormCopyPrefillMinRows;
        long rowLength = shape[^1];
        // The wide workgroups take rows of 4096 values and more, the subgroup rows rows of up to 256: never both.
        int wideThreads = RowNormWideThreads(rowLength);
        long wideMaxRows = Math.Max(_opt.ComputeUnits, 1);
        // The FP4 rows only above the wide workgroups' steps (decode batches) by default. #1126: a 1024-thread workgroup per row coded its
        // row's groups on a quarter of its threads (RTX 5090, Qwen3-8B-FP4 at 64 rows: norm 3.3 → 6.9 µs). #1209 codes them on all threads,
        // four per group (Fp4QuadCoding): the norm's fastest launches stay at 3.6-3.8 µs, but the decode steps gain nothing measurable
        // over the two quantize_fp4 launches they save (RTX PRO 6000, 16-128 rows within ±1 %; benchmarks.md section 366), so it stays
        // opt-in (SHARPLIGHT_NORM_FP4_WIDE_MIN_ROWS).
        long fp4MinRows = wideThreads > 0 ? Math.Max(prefillRows, DiagnosticSwitches.NormFp4WideMinRows ?? wideMaxRows + 1) : prefillRows;
        bool fp4WideCoding = wideThreads > 0 && fp4MinRows <= wideMaxRows;
        int? fp4Output = fp8Output is null ? AddFp4CopyOutput(pass2Values, pass2Outputs, valueOutputs, prefill, fp4MinRows) : null;
        // The int8 codes of a static quantization read by int8 GEMMs (#1702): their q8_1 rows in the integer form, else the int-dot matvecs' rows.
        var integerQ8 = fp8Output is null && fp4Output is null ? AddIntegerQ8CopyOutput(pass2Values, pass2Outputs, valueOutputs) : null;
        // The int8 GEMMs' q8_1 rows (#1778) only above the wide workgroups' steps (decode batches), as the FP4 rows: RTX 5090, Qwen3.8-27B-AWQ-INT4
        // decode step at 40 rows 25.96 → 26.12 ms with them (191 launches fewer), 64 rows unchanged (docs/benchmarks/1778.md).
        long q8PrefillMinRows = wideThreads > 0 ? wideMaxRows + 1 : 0;
        var normQ8 = integerQ8 is null && fp8Output is null && fp4Output is null ? AddQ8CopyOutput(pass2Values, pass2Outputs, valueOutputs, q8PrefillMinRows) : null;
        (int Index, long ReaderRow, string Guard)? q8Output = integerQ8 is { } iq ? (iq.Index, iq.ReaderRow, $"p.rows >= {iq.From}u")
            : normQ8 is { } nq ? (nq.Index, nq.ReaderRow, nq.Guard) : null;
        // The int8 GEMMs' q8_1 rows of prompt steps (#1778): the f32 rows are skipped there where every reader takes those rows.
        (Value Value, long From, long Group)? promptQ8 = DiagnosticSwitches.NormQ8SkipRows && normQ8 is { From: { } q8From } pq
            ? (pq.Value, q8From, pq.ReaderRow / rowLength) : null;
        // The split rows of a split-f16 GEMM's x pass through the same shared row as the other quantized copies: only without them (#1352).
        var splitOutput = fp8Output is null && fp4Output is null && q8Output is null ? AddRowNormSplitOutput(pass2Values, pass2Outputs, valueOutputs, prefill) : null;
        // The integer q8_1 rows' direct stores also work on subgroup rows (rows up to 256 values).
        int subgroupRows = RowNormSubgroupRows(rowLength, fp8Output is not null, (q8Output is not null && integerQ8 is null) || fp4Output is not null || splitOutput is not null);
        int fp8Threads = RowNormFp8Threads(rowLength, fp8Output is not null, subgroupRows, wideThreads);
        int normalThreads = subgroupRows > 0 ? 32 * subgroupRows : fp8Threads > 0 ? fp8Threads : RowNormThreadsFor(rowLength);
        // Both forms of rows that take the wide workgroups sum in the wide form's order (#1453), so a row's norm does not change with the step's rows.
        int reductionLanes = wideThreads > 0 && subgroupRows == 0 && _opt.Has(DeviceFeatures.SubgroupOps) && wideThreads % normalThreads == 0 && DiagnosticSwitches.RowNormInvariant
            ? wideThreads : 0;
        RowNormKernelSource Source(IReadOnlyDictionary<int, string> pass2Guards, int threads, List<string> statements, IReadOnlyDictionary<int, string>? formLoads,
            bool skipPass1) => new()
        {
            Threads = threads,
            ReductionLanes = reductionLanes,
            SubgroupRows = threads == normalThreads ? subgroupRows : 0,
            Shape = shape,
            Inputs = inputs,
            PreStatements = statements,
            NormExpression = normExpr,
            Pass1Outputs = pass1Outputs,
            PostStatements = postStmts,
            Pass2Outputs = pass2Outputs,
            Pass2Guards = pass2Guards,
            RangedHalfOutputs = rangedCopies.ToDictionary(r => r.Half, r => (r.Source, r.Flags, r.Group)),
            CompleteRangedHalfOutputs = completeCopies,
            Fp8Output = fp8Output is { } index ? (index, prefillRows * fp8Group, fp8Group) : null,
            Fp8DenseScaleCapacity = fp8Output is { } dense ? DenseScaleCapacityOf(pass2Outputs[dense].Ref) : 0,
            Q8Output = q8Output,
            Q8Integer = integerQ8 is not null,
            SubgroupSize32 = _opt.SubgroupSize == 32,
            Bf16Inputs = bf16Inputs ?? new Dictionary<int, long>(),
            CustomLoads = formLoads is null ? customLoads ?? new Dictionary<int, string>()
                : new Dictionary<int, string>((customLoads ?? new Dictionary<int, string>()).Concat(formLoads.Where(l => customLoads?.ContainsKey(l.Key) != true))),
            SkipPass1Stores = skipPass1,
            Fp4Output = fp4Output is { } fp4Index ? (fp4Index, fp4MinRows) : null,
            Fp4QuadCoding = fp4WideCoding && threads == wideThreads,
            SplitOutput = splitOutput is { } so ? (so.Index, RowNormSplitMinRows, so.Halves) : null,
            HasWeight = w is not null,
            HasBias = bias is not null,
            Mode = mode,
            Epsilon = eps,
            UseSubgroupOps = _opt.Has(DeviceFeatures.SubgroupOps),
            CompactReduction = _compiler.CompilesCuda(_opt.Target),
            HeadNormExpression = head?.Expression,
            HeadHasWeight = head?.Weight is not null,
            HeadMode = head?.Mode ?? 0,
            HeadEpsilon = head?.Epsilon ?? 0,
        };
        var outputs = pass1Outputs.Concat(pass2Outputs).ToList();
        long rowsPerSymbol = ElementwiseCodegen.Pitches(shape)[0] / rowLength;
        KernelArg rows = symbol is null ? new UIntArg((uint)(ElementwiseCodegen.ElementCount(shape) / rowLength)) : new SymbolArg(symbol, rowsPerSymbol);
        Func<Bindings, long> rowCount = b => (symbol is null ? shape[0] : b[symbol]) * rowsPerSymbol;
        Func<Bindings, Grid> grid = b => new Grid((uint)((rowCount(b) + Math.Max(subgroupRows, 1) - 1) / Math.Max(subgroupRows, 1)));
        // Steps whose rows fit in one wave of workgroups (decode batches) take the wide workgroups, larger steps the 256-thread ones.
        Func<Bindings, bool> wide = b => wideThreads > 0 && rowCount(b) <= wideMaxRows;
        List<KernelVariant> Variants(IReadOnlyDictionary<int, string> pass2Guards, Func<Bindings, bool> when)
        {
            // The stored form (#1149) first, then each alternative serves its batches that no earlier one takes; the rest run the plain statements.
            var all = new List<KernelVariant>();
            Func<Bindings, bool> taken = _ => false;
            if (stored is not null)
            {
                all.AddRange(VariantsOf(pass2Guards, b => when(b) && stored.Serves(b), stored.PreStatements, stored.Loads, skipPass1: true));
                taken = stored.Serves;
            }

            foreach (var (statements, serves) in alternatives ?? [])
            {
                var before = taken;
                all.AddRange(VariantsOf(pass2Guards, b => when(b) && !before(b) && serves(b), statements, stored?.PlainLoads));
                taken = b => before(b) || serves(b);
            }

            var anyTaken = taken;
            all.AddRange(VariantsOf(pass2Guards, b => when(b) && !anyTaken(b), preStmts, stored?.PlainLoads));
            return all;
        }

        List<KernelVariant> VariantsOf(IReadOnlyDictionary<int, string> pass2Guards, Func<Bindings, bool> when, List<string> statements,
            IReadOnlyDictionary<int, string>? formLoads = null, bool skipPass1 = false)
        {
            var normal = _compiler.Compile("elementwise.slang", Source(pass2Guards, normalThreads, statements, formLoads, skipPass1).Build(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
            if (wideThreads == 0)
            {
                return [new KernelVariant(when, normal, grid)];
            }

            var wideKernel = _compiler.Compile("elementwise.slang", Source(pass2Guards, wideThreads, statements, formLoads, skipPass1).Build(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
            return [new KernelVariant(b => when(b) && wide(b), wideKernel, grid), new KernelVariant(b => when(b) && !wide(b), normal, grid)];
        }

        // The first step a norm-written copy serves: the FP4 rows start above the wide workgroups' steps.
        // The split rows from RowNormSplitMinRows; a value with another copy as well skips its f32 rows only where both are written.
        long CopyMinRows(Value v)
        {
            long other = _fp4Copies.TryGetValue(v, out var fp4) ? fp4.MinRows : prefillRows;
            return splitOutput is { } s && s.Value == v ? s.OtherCopy ? Math.Max(other, RowNormSplitMinRows) : RowNormSplitMinRows : other;
        }

        var variants = Variants(guards, _ => true);
        if (prefill.Count > 0 || integerQ8 is not null || promptQ8 is not null)
        {
            // From prefillRows rows (up to the value's _prefillCopyMaxRows, where its readers switch to the int8 GEMMs) the norm writes
            // the GEMMs' copies; it also skips the f32 rows of those values for those steps when every reader takes the copy there,
            // which is known once the whole segment is lowered (until then the kernel writing them is chosen).
            var skipGuards = new Dictionary<int, string>(guards);
            for (int i = 0; i < valueOutputs && pass2Values is not null && i < pass2Values.Count; i++)
            {
                if (integerQ8 is { } codes && codes.Value == pass2Values[i])
                {
                    // The integer q8_1 rows from their first row count (an f16 copy below it leaves the f32 rows written).
                    skipGuards[i] = $"p.rows < {codes.From}u";
                }
                else if (prefill.Contains(pass2Values[i]))
                {
                    // p.rows counts norm rows: a reader row of grouped copies holds `group` of them (_copyRowGroups).
                    long group = _copyRowGroups.GetValueOrDefault(pass2Values[i], 1);
                    long from = CopyMinRows(pass2Values[i]);
                    skipGuards[i] = _prefillCopyMaxRows.TryGetValue(pass2Values[i], out long upTo)
                        ? $"(p.rows < {from * group}u || p.rows > {upTo * group}u)"
                        : $"p.rows < {from * group}u";
                }
            }

            bool skip = false;
            var values = prefill.Where(v => integerQ8?.Value != v).ToArray();
            _deferredCopyChecks.Add(() => skip = values.All(v => ReadersUseCopy(v, CopyMinRows(v), _prefillCopyMaxRows.GetValueOrDefault(v, long.MaxValue)))
                                                 && (integerQ8 is not { } codes || ReadersUseCopy(codes.Value, codes.From)));
            if (promptQ8 is { } q8Rows)
            {
                // The int8 GEMMs' q8_1 rows (#1778) on top: the value's f32 rows also skipped from their first row count, where every
                // reader takes them (decided apart from the other copies, so either skip applies without the other).
                string Q8Guard(string? other) => other is null ? $"p.rows < {q8Rows.From * q8Rows.Group}u" : $"({other} && p.rows < {q8Rows.From * q8Rows.Group}u)";
                int index = pass2Values!.ToList().IndexOf(q8Rows.Value);
                var q8Guards = new Dictionary<int, string>(guards) { [index] = Q8Guard(guards.GetValueOrDefault(index)) };
                var bothGuards = new Dictionary<int, string>(skipGuards) { [index] = Q8Guard(skipGuards.GetValueOrDefault(index)) };
                bool q8Skip = false;
                _deferredCopyChecks.Add(() => q8Skip = ReadersUseNormQ8Copy(q8Rows.Value, q8Rows.From));
                bool others = prefill.Count > 0 || integerQ8 is not null;
                variants = others
                    ? [.. Variants(guards, _ => !skip && !q8Skip), .. Variants(skipGuards, _ => skip && !q8Skip), .. Variants(q8Guards, _ => !skip && q8Skip),
                        .. Variants(bothGuards, _ => skip && q8Skip)]
                    : [.. Variants(guards, _ => !q8Skip), .. Variants(q8Guards, _ => q8Skip)];
            }
            else
            {
                variants = [.. Variants(guards, _ => !skip), .. Variants(skipGuards, _ => skip)];
            }
        }

        var weightOrFirstOutput = w ?? outputs[0].Ref;
        KernelArg[] headWeight = head is null ? [] : [Pointer(head.Weight ?? weightOrFirstOutput)];
        KernelArg[] biasArg = bias is null ? [] : [Pointer(bias)];
        TensorRef[] reads = [.. inputs, .. w is null ? [] : new[] { w }, .. bias is null ? [] : new[] { bias }, .. head?.Weight is { } hw ? new[] { hw } : []];
        Node[] nodeArray = [.. nodes];
        Emit(name, nodeArray, variants,
            [.. inputs.Select(r => (KernelArg)Pointer(r)), Pointer(weightOrFirstOutput), .. biasArg, .. headWeight, .. outputs.Select(o => (KernelArg)Pointer(o.Ref)), rows],
            reads, outputs.Select(o => o.Ref));

        // The ranged f16 copies: the flagged reader rows get their range scale, every row its scale word (#1147).
        foreach (var copy in rangedCopies)
        {
            long group = copy.Group;
            KernelArg readerRows = symbol is null ? new UIntArg((uint)(ElementwiseCodegen.ElementCount(shape) / rowLength / group)) : new SymbolArg(symbol, rowsPerSymbol / group);
            var written = copy.Written;
            EmitRangeFixup(name, nodeArray, pass2Outputs[copy.Source].Ref, copy.Copy, copy.FlagsRef, copy.ReaderK, b => rowCount(b) / group, readerRows,
                b => written(rowCount(b) / group), fromHalf: true);
        }
    }

    // loads: optional per-input load expressions replacing the elementwise load; a null expression means the input is only
    // addressed by other expressions (no load of its own).
    private void EmitElementwiseKernel(string name, IEnumerable<Node> nodes, long[] shape, string? symbol,
        List<TensorRef> inputs, List<(TensorRef Ref, string Expr)> outputs, List<string> stmts, IReadOnlyDictionary<int, string?>? loads = null,
        bool batchable = true)
    {
        if (shape.Any(d => d == 0))
        {
            return;   // empty tensor: nothing to compute (and the stride maths would divide by zero)
        }

        var pitches = ElementwiseCodegen.Pitches(shape);
        long inner = shape.Length == 0 ? 1 : pitches[0];
        var body = new StringBuilder();
        for (int i = 0; i < inputs.Count; i++)
        {
            bool customLoad = loads is not null && loads.ContainsKey(i);
            string? load = customLoad ? loads![i] : IsIntLocal(inputs[i].Type)
                ? $"p.in{i}[{ElementwiseCodegen.Offset(inputs[i], shape)}]"
                : ElementwiseCodegen.Load(inputs[i], i, shape);
            if (load is not null)
            {
                body.AppendLine($"  {(IsIntLocal(inputs[i].Type) && !customLoad ? "int" : "float")} a{i} = {load};");
            }
        }

        foreach (var statement in stmts)
        {
            body.AppendLine("  " + statement);
        }

        for (int i = 0; i < outputs.Count; i++)
        {
            body.AppendLine($"  p.out{i}[{ElementwiseCodegen.Offset(outputs[i].Ref, shape)}] = {ElementwiseCodegen.Store(outputs[i].Ref.Type, outputs[i].Expr)};");
        }

        Node[] nodeList = [.. nodes];
        TensorRef[] outRefs = [.. outputs.Select(o => o.Ref)];
        var part = new LaunchPart(name, nodeList, shape, symbol, inputs, outRefs, [.. inputs.Select(r => ElementwiseCodegen.PointerType(r.Type))],
            [.. outRefs.Select(r => ElementwiseCodegen.PointerType(r.Type))], body.ToString(), [], inputs, outRefs, EmitAlone);
        if (!batchable || !TryBatch(part))
        {
            EmitAlone();
        }

        void EmitAlone()
        {
            var sb = new StringBuilder();
            sb.AppendLine("#include \"math_ext.slang\"");
            sb.AppendLine("struct Params {");
            for (int i = 0; i < inputs.Count; i++)
            {
                sb.AppendLine($"  {ElementwiseCodegen.PointerType(inputs[i].Type)}* in{i};");
            }

            for (int i = 0; i < outputs.Count; i++)
            {
                sb.AppendLine($"  {ElementwiseCodegen.PointerType(outputs[i].Ref.Type)}* out{i};");
            }

            sb.AppendLine("  uint n;");
            sb.AppendLine("};");
            sb.AppendLine("[shader(\"compute\")] [numthreads(256, 1, 1)]");
            sb.AppendLine("void main(uint3 dtid : SV_DispatchThreadID, uniform Params p) {");
            var vector = loads is null || loads.Count == 0 ? VectorElementwiseBody(shape, pitches, inputs, outputs, stmts) : null;
            if (vector is not null)
            {
                sb.Append(vector);
            }
            else
            {
                sb.AppendLine("  uint idx = dtid.x; if (idx >= p.n) return;");
                ElementwiseCodegen.AppendCoordinates(sb, "  ", shape, pitches);
                sb.Append(body);
            }

            sb.AppendLine("}");

            var kernel = _compiler.Compile("elementwise.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
            KernelArg count = symbol is null ? new UIntArg((uint)ElementwiseCodegen.ElementCount(shape)) : new SymbolArg(symbol, inner);
            int perThread = vector is null ? 256 : 256 * VectorWidth;
            Emit(name, nodeList,
                [Always(kernel, b => new Grid(Grid.Div((symbol is not null ? b[symbol] : shape.Length == 0 ? 1 : shape[0]) * inner, perThread)))],
                [.. inputs.Select(r => (KernelArg)Pointer(r)), .. outRefs.Select(o => (KernelArg)Pointer(o)), count],
                inputs, outRefs);
        }
    }

    /// <summary>Elements per thread of the vectorized elementwise kernels (<see cref="VectorElementwiseBody"/>).</summary>
    private const int VectorWidth = 4;

    /// <summary>
    /// The body of a generated elementwise kernel in which each thread computes <see cref="VectorWidth"/> consecutive elements of the last axis
    /// (#2818), or null where it does not apply. Inputs and outputs dense along the last axis at 16-byte aligned element offsets (f32 values of
    /// the activation arena, every other axis' stride a multiple of 4) move as one <c>float4</c>; inputs broadcast along it are loaded once; the
    /// others element by element. Qwen4-35B-A3B's hyper-connection injection x + y · inject ([T, 4, 2048] f32, 2,048 rows) took ~103 µs
    /// at ~1.3 TB/s with one element and its index divisions per thread. Where it applies: <see cref="VectorElementwiseTarget"/>.
    /// </summary>
    /// <summary>
    /// Whether the generated elementwise kernels of this target take <see cref="VectorWidth"/> elements per thread (#2889). The accesses go
    /// through <c>LOAD16AF</c> / <c>STORE16A</c>, so SPIR-V declares <c>Aligned 16</c> (a plain <c>float4*</c> access declares the element's 4,
    /// which NVIDIA's Vulkan compiler splits into 4-byte accesses) and MSL reads a <c>packed_float4</c>; arena offsets are multiples of 16
    /// bytes from a base that is a multiple of 256. On by default where the vector access pays: CUDA (#2818) and HIP (CUDA C++ through
    /// hiprtc), Vulkan devices with <see cref="DeviceFeatures.AlignedVectorLoads"/> (NVIDIA Ada / Blackwell). Off on Metal and on other Vulkan
    /// devices: on the Apple M6 a [2048, 4, 2048] injection and a [2048, 8192] chain are DRAM bound either way (Metal ±1 %, MoltenVK 3-5 %
    /// slower, docs/benchmarks/2889.md). Never on WGSL, whose emulated pointers take no <c>float4*</c> casts.
    /// <c>SHARPLIGHT_ELEMENTWISE_VEC4=0|1</c> overrides the choice.
    /// </summary>
    private bool VectorElementwiseTarget()
        => _opt.Target != ShaderTarget.Wgsl && (DiagnosticSwitches.ElementwiseVector
            ?? (_compiler.CompilesCuda(_opt.Target) || (_opt.Target == ShaderTarget.SpirV && _opt.Has(DeviceFeatures.AlignedVectorLoads))));

    private string? VectorElementwiseBody(long[] shape, long[] pitches, List<TensorRef> inputs, List<(TensorRef Ref, string Expr)> outputs, List<string> stmts)
    {
        if (!VectorElementwiseTarget() || shape.Length == 0 || shape[^1] % VectorWidth != 0)
        {
            return null;
        }

        int last = shape.Length - 1;
        // 0: element by element, 1: float4, 2: broadcast along the last axis.
        int Mode(TensorRef r)
        {
            if (r.Rank == 0 || r.Shape[^1] == 1 || r.Strides[^1] == 0)
            {
                return 2;
            }

            bool aligned = r.Type == DataType.F32 && r.Buffer == _arena && r.Strides[^1] == 1 && r.Shape[^1] == shape[^1] && r.ByteOffset % 16 == 0
                && r.Strides.Take(r.Rank - 1).All(st => st % VectorWidth == 0);
            return aligned ? 1 : 0;
        }

        var inModes = inputs.Select(Mode).ToArray();
        var outModes = outputs.Select(o => Mode(o.Ref) == 1 ? 1 : 0).ToArray();
        if (!inModes.Contains(1) && !outModes.Contains(1))
        {
            return null;
        }

        var sb = new StringBuilder();
        sb.AppendLine($"  uint ib = dtid.x * {VectorWidth}u; if (ib >= p.n) return;");
        for (int axis = 0; axis < last; axis++)
        {
            sb.AppendLine(axis == 0 ? $"  uint d0 = ib / {pitches[0]}u;" : $"  uint d{axis} = (ib / {pitches[axis]}u) % {shape[axis]}u;");
        }

        sb.AppendLine(last == 0 ? "  uint db = ib;" : $"  uint db = ib % {shape[last]}u;");
        for (int i = 0; i < inputs.Count; i++)
        {
            bool isInt = IsIntLocal(inputs[i].Type);
            if (inModes[i] == 1)
            {
                sb.AppendLine($"  float4 va{i} = LOAD16AF(p.in{i} + ({ElementwiseCodegen.Offset(inputs[i], shape, "db")}));");
            }
            else if (inModes[i] == 2)
            {
                string load = isInt ? $"p.in{i}[{ElementwiseCodegen.Offset(inputs[i], shape, "db")}]" : ElementwiseCodegen.Load(inputs[i], i, shape, "db");
                sb.AppendLine($"  {(isInt ? "int" : "float")} sa{i} = {load};");
            }
        }

        for (int o = 0; o < outputs.Count; o++)
        {
            if (outModes[o] == 1)
            {
                sb.AppendLine($"  float4 vo{o};");
            }
        }

        sb.AppendLine($"  [ForceUnroll] for (uint e = 0; e < {VectorWidth}u; e++) {{");
        sb.AppendLine($"    uint d{last} = db + e; uint idx = ib + e;");
        for (int i = 0; i < inputs.Count; i++)
        {
            bool isInt = IsIntLocal(inputs[i].Type);
            string value = inModes[i] switch
            {
                1 => $"va{i}[e]",
                2 => $"sa{i}",
                _ => isInt ? $"p.in{i}[{ElementwiseCodegen.Offset(inputs[i], shape)}]" : ElementwiseCodegen.Load(inputs[i], i, shape),
            };
            sb.AppendLine($"    {(isInt ? "int" : "float")} a{i} = {value};");
        }

        foreach (var statement in stmts)
        {
            sb.AppendLine("    " + statement);
        }

        for (int o = 0; o < outputs.Count; o++)
        {
            sb.AppendLine(outModes[o] == 1
                ? $"    vo{o}[e] = {outputs[o].Expr};"
                : $"    p.out{o}[{ElementwiseCodegen.Offset(outputs[o].Ref, shape)}] = {ElementwiseCodegen.Store(outputs[o].Ref.Type, outputs[o].Expr)};");
        }

        sb.AppendLine("  }");
        for (int o = 0; o < outputs.Count; o++)
        {
            if (outModes[o] == 1)
            {
                sb.AppendLine($"  STORE16A((float4*)(p.out{o} + ({ElementwiseCodegen.Offset(outputs[o].Ref, shape, "db")})), vo{o});");
            }
        }

        return sb.ToString();
    }
}
