using System.Text;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Folded max pools (<see cref="LoweringUnit.PoolHead"/>) over int8 codes that an int8 convolution stores in their int8 channels-last
    /// form (#1735): registered as that value's int8 readers, so the convolution stores only the int8 form and the pool reads it.
    /// </summary>
    private readonly HashSet<Node> _int8Pools = [];

    /// <summary>Int8 convolutions with a max pool in their store (<see cref="PlanConvPools"/>, #1904).</summary>
    private readonly HashSet<Node> _pooledConvs = [];

    /// <summary>
    /// Max pools whose output is itself int8 codes int8 convolutions read (<see cref="QuantizedProducts.PooledCodesEnabled"/>, #1929 / #1931:
    /// ResNet's stem) and otherwise only int8 convolution store epilogues (the identity shortcut's dequantize in layer1's second conv): the
    /// pool's launch writes their int8 channels-last form (<see cref="LowerPoolCodes"/>, or the stem's store on CUDA, <see cref="PlanConvPools"/>),
    /// so no reader stages them. The value: whether a reader may need the f32 output too (an epilogue; stored unless those epilogues read the
    /// codes, <see cref="PlanInt8Residuals"/>).
    /// </summary>
    private readonly Dictionary<Node, bool> _int8CodePools = [];

    /// <summary>
    /// Folds a 2-D max pool into the fused elementwise group that reads it when that group stores the int8 channels-last codes of int8
    /// convolutions (<see cref="TryLowerElementwiseInt8"/>, #1735: ResNet's stem Relu → QDQ → MaxPool → QDQ → int8 conv), or when the pool's
    /// output is itself the codes int8 convolutions read (#1931: the requantization after the pool dropped, <see cref="QuantizedProducts.PooledCodesEnabled"/>)
    /// and the group is its only other reader (the dequantized residual <c>Mul(P, s)</c>). The group's kernel then takes each element's
    /// window maximum from the pool's input itself (<see cref="PoolWindowMax"/>, the expression of spatial.slang's <c>pool_output</c>),
    /// so the pool's f32 output is neither stored nor read back; pooled codes are stored as they are (an identity epilogue). A pool whose
    /// codes int8 convolutions read and no group folds writes their int8 form itself (<see cref="_int8CodePools"/>). Runs after <see cref="PlanInt8ConvInputs"/>
    /// (which values int8 convolutions read) and before liveness; the pool then runs at the group's place, so no unit in between may write
    /// state, and every int8 convolution reading pooled codes comes after the group.
    /// </summary>
    private void PlanPoolHeads(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvInt8Pool || !DiagnosticSwitches.ConvInt8Producers || !DiagnosticSwitches.ConvInt8Elementwise || _int8ConvInputs.Count == 0)
        {
            return;
        }

        var consumers = ConsumersByValue();
        var position = new Dictionary<Node, int>();
        var unitOf = new Dictionary<Node, int>();
        for (int i = 0; i < units.Count; i++)
        {
            if (units[i].Node is { Op.Name: "Pool" } pool)
            {
                position[pool] = i;
            }

            foreach (var node in units[i].Nodes)
            {
                unitOf[node] = i;
            }
        }

        var removed = new HashSet<LoweringUnit>();
        for (int j = 0; j < units.Count; j++)
        {
            var unit = units[j];
            if (unit.Fused is not { } group || unit.Dual is not null || unit.NormHead is not null || unit.NormTail is not null || unit.Gathers is not null
                || unit.Absorbed is not null || unit.ConvHead is not null || unit.MatMulHead is not null || unit.ExpertSum is not null
                || unit.SlicedEpilogues is not null || unit.SliceHead is not null || unit.FusedOutputs is null)
            {
                continue;
            }

            var inGroup = group.ToHashSet();
            var shape = group[0].Output.Shape;
            var external = group.SelectMany(n => n.Inputs).Where(v => v.Producer is null || !inGroup.Contains(v.Producer)).Distinct().ToList();
            var pools = external.Where(v => v.Producer is { Op.Name: "Pool" } p && position.ContainsKey(p)).ToList();
            if (pools is not [var pooled] || pooled.Producer is not { } node || external.Any(v => v.Type != DataType.F32)
                || group.Any(n => n.Outputs.Any(o => o.Type != DataType.F32)))
            {
                continue;
            }

            // #1931: the pool's output is the codes int8 convolutions read, scheduled after the group (which then writes their int8 form).
            bool pooledCodes = PooledCodesFoldable(node, consumers) && consumers[pooled].All(r => inGroup.Contains(r) || unitOf.GetValueOrDefault(r, -1) > j);
            if (!PoolFoldable(node, shape, consumers, pooledCodes ? [.. inGroup, .. _int8ConvInputs[pooled]] : inGroup)
                || (!pooledCodes && !unit.FusedOutputs.Any(v => _int8ConvInputs.ContainsKey(v) && v.Shape.Equals(shape))))
            {
                continue;
            }

            int at = position[node];
            if (at > j || removed.Contains(units[at]) || units.Skip(at + 1).Take(j - at - 1).Any(u => u.Nodes.Any(n => !n.Writes.IsEmpty)))
            {
                continue;
            }

            unit.PoolHead = node;
            removed.Add(units[at]);
            ReadPoolCodes(node, units, consumers);
        }

        units.RemoveAll(removed.Contains);

        // #1931: a pool whose codes int8 convolutions read, and otherwise only int8 convolutions' store epilogues, writes their int8 form.
        var epilogues = units.Where(u => u.ConvHead is { } conv && UseConvInt8(conv)).SelectMany(u => u.Fused ?? []).ToHashSet();
        foreach (var unit in units)
        {
            if (unit.Node is { Op.Name: "Pool" } pool && position.ContainsKey(pool) && PooledCodesFoldable(pool, consumers)
                && PoolFoldable(pool, pool.Output.Shape, consumers, [.. _int8ConvInputs[pool.Output], .. epilogues]))
            {
                _int8CodePools[pool] = !consumers[pool.Output].All(_int8ConvInputs[pool.Output].Contains);
                ReadPoolCodes(pool, units, consumers);
            }
        }
    }

    /// <summary>
    /// True when the output of max pool <paramref name="pool"/> is int8 codes (<see cref="QuantizedProducts.IsInt8"/>, #1929) that int8
    /// convolutions read as their input (<see cref="_int8ConvInputs"/>), of fixed [C, H, W] (#1931).
    /// </summary>
    private bool PooledCodesFoldable(Node pool, Dictionary<Value, List<Node>> consumers)
    {
        var y = pool.Output;
        return _int8ConvInputs.ContainsKey(y) && QuantizedProducts.IsInt8(y) && y.Rank == 4 && !y.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
               && consumers.ContainsKey(y);
    }

    /// <summary>
    /// For a folded max pool <paramref name="pool"/> over the int8 codes of an int8 convolution (<see cref="Int8PoolInput"/>): registers the
    /// pool as one more int8 reader of those codes (<see cref="_int8Pools"/>), so the convolution stores only their int8 form.
    /// </summary>
    private void ReadPoolCodes(Node pool, List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        if (!DiagnosticSwitches.ConvInt8PoolCodes || Int8PoolInput(pool, units, consumers) is not { } x)
        {
            return;
        }

        // The pool reads the codes' int8 channels-last form: one more int8 reader of the value (PlanInt8ConvInputs).
        if (!_int8ConvInputs.TryGetValue(x, out var readers))
        {
            _int8ConvInputs[x] = readers = [];
        }

        readers.Add(pool);
        _int8ConvInputReads[x] = consumers[x].Count;
        if (consumers[x].Count == readers.Count && !_segmentOutputs.Contains(x))
        {
            _int8ConvInputsOnly.Add(x);
        }

        _int8Pools.Add(pool);
    }

    /// <summary>
    /// Lowers max pool <paramref name="pool"/> of <see cref="_int8CodePools"/> (#1931) as the int8 store of <see cref="TryLowerElementwiseInt8"/>
    /// without a group: each element's window maximum (<see cref="PoolWindowMax"/>) stored as the int8 channels-last codes its int8
    /// convolution readers take, and as f32 for the batches whose epilogue readers need it (<see cref="LowerInt8ResidualProducer"/>).
    /// </summary>
    private void LowerPoolCodes(Node pool)
    {
        var y = pool.Output;
        var x = _int8Pools.Contains(pool) ? ConvInt8Input(pool, pool.Inputs[0].Shape[1].Fixed) : Ref(pool.Inputs[0]);
        if (x.Type != DataType.F32 && x.Type != DataType.I8)
        {
            throw new InvalidOperationException($"Pool {y.Name}: the pool of int8 codes reads {x.Type}.");
        }

        bool Lower(bool storeY, bool again)
        {
            List<Value> outputs = storeY ? [y] : [];
            List<(TensorRef, string)> refs = storeY ? [(Produce(y), "a0")] : [];
            var inline = new Dictionary<int, string> { [0] = PoolWindowMax(pool, x, 0) };
            return TryLowerElementwiseInt8("Pool", [], BoundShape(y.Shape), y.Shape.Symbol, [x], outputs, refs, [], (y, "a0"), inline, pool)
                   ? true
                   : throw new InvalidOperationException($"Pool {y.Name}: the pool of int8 codes has no int8 store.");
        }

        if (_int8CodePools[pool])
        {
            LowerInt8ResidualProducer(y, Lower);
        }
        else
        {
            Lower(false, false);
        }
    }

    /// <summary>
    /// The input of folded max pool <paramref name="pool"/> when it is int8 codes (<see cref="QuantizedProducts.IsInt8"/>, a pool of the codes:
    /// <c>QuantizedProducts.RewriteMaxPool</c>) of fixed [C, H, W] with C a multiple of 16, produced by an int8 convolution (alone or with its
    /// store epilogue), which then stores their int8 channels-last form (<see cref="Int8OutputFor"/>); else null.
    /// </summary>
    private Value? Int8PoolInput(Node pool, List<LoweringUnit> units, Dictionary<Value, List<Node>> consumers)
    {
        var x = pool.Inputs[0];
        if (!QuantizedProducts.IsInt8(x) || x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic) || x.Shape[1].Fixed % 16 != 0 || !consumers.ContainsKey(x))
        {
            return null;
        }

        return units.Any(u => (u.Node is { } conv && conv.Output == x && UseConvInt8(conv))
                              || (u.ConvHead is { } head && UseConvInt8(head) && u.FusedOutputs is [var only] && only == x)) ? x : null;
    }

    /// <summary>
    /// True when <paramref name="pool"/> is a plain 2-D max pool over f32 [N, C, H, W] with output <paramref name="shape"/> that only
    /// <paramref name="readers"/> read (no segment output, no concatenation slot or channels-last part).
    /// </summary>
    private bool PoolFoldable(Node pool, Shape shape, Dictionary<Value, List<Node>> consumers, HashSet<Node> readers)
    {
        var a = pool.Attributes;
        var y = pool.Output;
        return pool.Outputs.Length == 1 && pool.Writes.IsEmpty && a.Get("mode", "max") == "max" && a.Get<long[]>("kernel") is { Length: 2 }
               && pool.Inputs[0].Type == DataType.F32 && pool.Inputs[0].Rank == 4 && y.Type == DataType.F32 && y.Shape.Equals(shape)
               && !_segmentOutputs.Contains(y) && !_concatSlices.ContainsKey(y) && !_channelsLastParts.ContainsKey(y)
               && consumers.TryGetValue(y, out var reads) && reads.All(readers.Contains);
    }

    /// <summary>
    /// The statements defining <c>a{index}</c> as max pool <paramref name="pool"/>'s value at element (d0, d1, d2, d3) of its output, read
    /// from its input <paramref name="x"/> (<c>p.in{index}</c>): spatial.slang's <c>pool_output</c> for MODE 0, so every value is the pool's.
    /// </summary>
    /// <param name="pool">The pool.</param>
    /// <param name="x">Its input: f32 [N, C, H, W] (any strides), or int8 channels-last [N][H][W][C] of codes read as 32-bit words
    /// (<see cref="_int8Pools"/>), whose largest code in the window is the value (the lowest f32 for a window without taps, as the pool).</param>
    /// <param name="index">The input's index.</param>
    private static string PoolWindowMax(Node pool, TensorRef x, int index)
    {
        var a = pool.Attributes;
        var kernel = a.Get<long[]>("kernel");
        var st = a.Get("strides", new long[] { 1, 1 });
        var pd = a.Get("pads", new long[] { 0, 0, 0, 0 });
        var dl = a.Get("dilations", new long[] { 1, 1 });
        string v = "a" + index;
        var sb = new StringBuilder();
        if (x.Type == DataType.I8)
        {
            long h = x.Shape[1], w = x.Shape[2], c = x.Shape[3];
            sb.Append($"float {v} = -3.4028235e38; ");
            sb.Append($"{{ int m{index} = -129; uint px{index} = d0 * {h * w}u; uint sh{index} = 24u - 8u * (d1 & 3u); ");
            sb.Append($"int hs{index} = int(d2) * {st[0]} - {pd[0]}; int ws{index} = int(d3) * {st[1]} - {pd[1]}; ");
            sb.Append($"for (int kh = 0; kh < {kernel[0]}; kh++) {{ int ih = hs{index} + kh * {dl[0]}; if (uint(ih) >= {h}u) {{ continue; }} ");
            sb.Append($"for (int kw = 0; kw < {kernel[1]}; kw++) {{ int iw = ws{index} + kw * {dl[1]}; if (uint(iw) >= {w}u) {{ continue; }} ");
            sb.Append($"uint word = p.in{index}[((px{index} + uint(ih) * {w}u + uint(iw)) * {c}u + d1) >> 2]; m{index} = max(m{index}, int(word << sh{index}) >> 24); }} }} ");
            sb.Append($"if (m{index} > -129) {{ {v} = float(m{index}); }} }}");
            return sb.ToString();
        }

        sb.Append($"float {v} = -3.4028235e38; ");
        sb.Append($"{{ float* xp{index} = p.in{index} + uint64_t(d0) * {x.Strides[0]}u + uint64_t(d1) * {x.Strides[1]}u; ");
        sb.Append($"int hs{index} = int(d2) * {st[0]} - {pd[0]}; int ws{index} = int(d3) * {st[1]} - {pd[1]}; ");
        sb.Append($"for (int kh = 0; kh < {kernel[0]}; kh++) {{ int ih = hs{index} + kh * {dl[0]}; if (uint(ih) >= {x.Shape[2]}u) {{ continue; }} ");
        sb.Append($"for (int kw = 0; kw < {kernel[1]}; kw++) {{ int iw = ws{index} + kw * {dl[1]}; if (uint(iw) >= {x.Shape[3]}u) {{ continue; }} ");
        sb.Append($"{v} = max({v}, xp{index}[ih * {x.Strides[2]} + iw * {x.Strides[3]}]); }} }} }}");
        return sb.ToString();
    }

    /// <summary>
    /// Moves a folded max pool over int8 convolution codes (<see cref="_int8Pools"/>) and its group into the store of the convolution
    /// producing those codes (<see cref="LoweringUnit.PoolTail"/>, #1904, CUDA only): ResNet's stem → max pool → QDQ. The convolution's
    /// codes then never reach memory (25.7 MB at batch 32 for ResNet-18's stem) and the pool's launch, which read them back, is gone. Needs
    /// the codes read only by the pool, a pool without dilation whose block region fits a tile (<see cref="ConvPoolOf"/>), and a group
    /// the store can express. Runs after the concatenation planning (a pool output in a concatenation keeps its launch) and before
    /// liveness; moving the group to the convolution's place is safe, as it reads only the codes and constants.
    /// </summary>
    private void PlanConvPools(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvInt8PoolConv || _int8Pools.Count == 0 || !_compiler.CompilesCuda(_opt.Target))
        {
            return;
        }

        var consumers = ConsumersByValue();
        var removed = new HashSet<LoweringUnit>();
        foreach (var tail in units)
        {
            if (FoldedPoolOf(tail) is not { } pool || !_int8Pools.Contains(pool))
            {
                continue;
            }

            var x = pool.Inputs[0];
            var head = units.FirstOrDefault(u => u.ConvHead is not null && u.FusedOutputs is [var only] && only == x);
            if (head is null || head.ConvCodes is not null || head.PoolTail is not null || removed.Contains(head) || _convConcats.ContainsKey(head.ConvHead!.Inputs[0])
                || _int8ConvInputs.GetValueOrDefault(x) is not [var reader] || reader != pool || consumers[x].Count != 1 || _segmentOutputs.Contains(x)
                || ConvPoolOf(tail, head.ConvHead, consumers) is null)
            {
                continue;
            }

            head.PoolTail = tail;
            removed.Add(tail);
            _pooledConvs.Add(head.ConvHead);
        }

        units.RemoveAll(removed.Contains);
    }

    /// <summary>
    /// The folded max pool of <paramref name="unit"/>: its <see cref="LoweringUnit.PoolHead"/>, or the pool of a single-node unit of
    /// <see cref="_int8CodePools"/> (#1931); else null.
    /// </summary>
    private Node? FoldedPoolOf(LoweringUnit unit)
        => unit.PoolHead ?? (unit.Node is { Op.Name: "Pool" } pool && _int8CodePools.ContainsKey(pool) ? pool : null);

    /// <summary>
    /// The pool of <paramref name="tail"/> (a unit with a <see cref="LoweringUnit.PoolHead"/>, or a pool of <see cref="_int8CodePools"/>) as int8 convolution <paramref name="conv"/>'s
    /// store (<see cref="ConvInt8Pool"/>), or null where it does not apply. The block: of 128 or 256 conv pixels (4 or 8 x 2 warps), the
    /// pooled block whose window region fits and that computes the fewest conv rows over the image (ResNet-18's stem → 56 x 56 pool:
    /// 7 x 8 pooled pixels over 15 x 17 conv pixels in 256 rows, 1.14x the conv's pixels).
    /// </summary>
    private ConvInt8Pool? ConvPoolOf(LoweringUnit tail, Node conv, Dictionary<Value, List<Node>>? consumers = null)
    {
        var pool = FoldedPoolOf(tail)!;
        List<Node> group = tail.Fused ?? [];
        List<Value> outputs = tail.FusedOutputs ?? [];
        var a = pool.Attributes;
        var y = pool.Output;
        if (!UseConvInt8(conv) || !_compiler.CompilesCuda(_opt.Target) || a.Get<long[]>("kernel") is not { Length: 2 } kernel
            || a.Get("dilations", new long[] { 1, 1 }).Any(d => d != 1) || y.Rank != 4 || y.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
            || conv.Output.Shape[1] is not { IsSymbolic: false } oc || oc.Fixed % 16 != 0 || y.Shape[1].Fixed != oc.Fixed)
        {
            return null;
        }

        var inGroup = group.ToHashSet();
        var shape = y.Shape;
        var external = group.SelectMany(n => n.Inputs).Where(v => v != y && (v.Producer is null || !inGroup.Contains(v.Producer))).Distinct();
        if (group.Any(n => !s_nativeMmqEpilogueOps.Contains(n.Op.Name)) || !external.All(v => EpilogueLiteral(v) is not null || ConvEpilogueArgKind(v, shape) >= 0))
        {
            return null;
        }

        consumers ??= ConsumersByValue();
        // The codes: a group output (#1904), or the pooled codes themselves (#1931, stored as they are; then no group output is codes).
        var codes = outputs.Where(v => _int8ConvInputs.ContainsKey(v) && v.Shape.Equals(shape) && QuantizedProducts.IsInt8(v)).ToList();
        if (_int8ConvInputs.ContainsKey(y) && QuantizedProducts.IsInt8(y))
        {
            codes = codes.Count == 0 ? [y] : [];
        }

        // A pool of _int8CodePools whose epilogue readers may need its f32 output stores it beside the codes (Output = Codes = the pool's output).
        bool f32 = group.Count == 0 && _int8CodePools.GetValueOrDefault(pool);
        if (codes is not [var c] || _segmentOutputs.Contains(c) || _concatSlices.ContainsKey(c) || _channelsLastParts.ContainsKey(c)
            || !consumers[c].Where(r => !inGroup.Contains(r)).All(r => (UseConvInt8(r) && r.Inputs[0] == c && r.Inputs.Skip(1).All(i => i != c)) || f32))
        {
            return null;
        }

        var rest = outputs.Where(v => v != c).ToList();
        if (rest.Count > 1 || rest.Any(v => v.Type != DataType.F32 || !v.Shape.Equals(shape) || _concatSlices.ContainsKey(v) || _channelsLastParts.ContainsKey(v)))
        {
            return null;
        }

        var st = a.Get("strides", new long[] { 1, 1 });
        long pho = shape[2].Fixed, pwo = shape[3].Fixed;
        (int Rows, int Cols, int WarpsM, long Cost)? best = null;
        foreach (int warpsM in new[] { 4, 8 })
        {
            int bm = warpsM * 32;
            if ((DiagnosticSwitches.ConvInt8PoolRows is { } rows && rows != bm)
                || ConvInt8PoolSharedBytes(warpsM) > _opt.MaxSharedMemory)
            {
                continue;
            }

            for (long ph = 1; ph <= pho; ph++)
            {
                for (long pw = 1; pw <= pwo; pw++)
                {
                    if (((ph - 1) * st[0] + kernel[0]) * ((pw - 1) * st[1] + kernel[1]) > bm)
                    {
                        continue;
                    }

                    long cost = (pho + ph - 1) / ph * ((pwo + pw - 1) / pw) * bm;
                    if (best is not { } b || cost < b.Cost || (cost == b.Cost && pw > b.Cols))
                    {
                        best = ((int)ph, (int)pw, warpsM, cost);
                    }
                }
            }
        }

        if (best is not { } chosen)
        {
            return null;
        }

        // Pooled codes without a group output: an empty group whose output is the pooled value (m0 in CI8_POOL_EPI).
        var epilogue = rest is [var f] ? new ConvEpilogue(group, f, c) : f32 ? new ConvEpilogue(group, c, c) : new ConvEpilogue(group, c);
        return new ConvInt8Pool(pool, epilogue, chosen.Rows, chosen.Cols, chosen.WarpsM);
    }

    /// <summary>The <c>cp.async</c> stages of <c>conv_int8.cu</c> with a folded pool (<see cref="ConvInt8Pool"/>).</summary>
    private static int ConvInt8PoolStages => DiagnosticSwitches.ConvInt8PoolStages ?? ConvInt8Config.Stages;

    /// <summary>Dynamic shared memory of <c>conv_int8.cu</c> with a folded pool and <paramref name="warpsM"/> x 2 warps (64-value steps).</summary>
    private static int ConvInt8PoolSharedBytes(int warpsM) => ConvInt8PoolStages * (warpsM * 32 + 64) * (ConvInt8StepK + 16);
}
