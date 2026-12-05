using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Concatenation input → (concatenation output, byte offset of its slice, strides of the slice or null for the output's own): the
    /// producer writes into the slice directly. Strides are set for the source of a permuted input (<see cref="TryPlanPermutedSlice"/>).
    /// </summary>
    private readonly Dictionary<Value, (Value Concat, long ByteOffset, long[]? Strides)> _concatSlices = [];

    /// <summary>
    /// Concatenation inputs that are views (permutations) of a value computed in the concatenation's slice
    /// (<see cref="TryPlanPermutedSlice"/>) → the values whose kernels write that slice: the concatenation does not read the input and
    /// is scheduled next to those kernels rather than after them.
    /// </summary>
    private readonly Dictionary<Value, Value[]> _permutedSliceInputs = [];

    /// <summary>
    /// Write groups (<see cref="KernelLaunch.WriteGroup"/>) of segment output buffers holding a concatenation with a permuted input computed
    /// in place: the slice's writers and the concatenation's copies write disjoint elements of the buffer but interleaved byte ranges
    /// (MultiHeadAttention's present key: per head the past rows, then the new row), which would otherwise order the copy after the
    /// writers. Launches whose writes all lie in such a buffer join its group (<see cref="Emit"/>); output buffers are never reused for
    /// other values, and reads still order against the group's writes.
    /// </summary>
    private readonly Dictionary<BufferDecl, object> _sliceWriteGroups = [];

    /// <summary>
    /// Values computed densely in their concatenation slice whatever the output's strides: sources of reshaped inputs
    /// (<see cref="TryPlanReshapedSlice"/>), whose rank and shape differ from the slice's.
    /// </summary>
    private readonly HashSet<Value> _denseConcatSlices = [];

    /// <summary>Concatenation outputs with at least one input computed in place.</summary>
    private readonly HashSet<Value> _concatSliceRoots = [];

    /// <summary>
    /// Ops whose lowering stores its rank-4 f32 output element by element through all four output strides (<c>YS_N</c> .. <c>YS_W</c>), so
    /// it can fill a strided slice through a reshape (<see cref="TryPlanStridedReshapeSlice"/>).
    /// </summary>
    private static readonly HashSet<string> s_stridedOutputWriters = ["GridSample"];

    /// <summary>Ops whose lowering writes its rank-4 output through the output's outermost stride, so it can fill a batch-strided slice.</summary>
    private static readonly HashSet<string> s_batchStridedWriters = ["Resize"];

    /// <summary>
    /// Ops that read their input 0 through all four strides (<c>XS_N</c> .. <c>XS_W</c> macros), so a batch-strided slice may also feed
    /// them besides the concatenation (a DenseNet / HGNet block's conv output feeds the next conv and the block's concatenation).
    /// </summary>
    private static readonly HashSet<string> s_stridedReaders = ["Conv", "Pool", "Resize"];

    /// <summary>Largest gap between the batch items of a batch-strided conv output (<see cref="ConvOutputGap"/>), a 32-bit kernel macro.</summary>
    private const long MaxConvOutputGap = int.MaxValue;

    /// <summary>
    /// Plans concatenations whose inputs are computed in place, in their slices of the output, so the concatenation needs no
    /// launch for them (the copy of a feature-pyramid head, e.g. SegFormer's 4 x 256 channels, costs a full read and write of
    /// the output). A slice is either contiguous (every axis before the concatenation axis has extent 1, see
    /// <see cref="HasSlices"/>: any producer) or batch-strided (only the outermost axis before it is longer: producers in
    /// <see cref="s_batchStridedWriters"/> and 2-D convolutions, alone or with their fused epilogue, whose value is read elsewhere only by
    /// <see cref="s_stridedReaders"/>). An input qualifies when it is produced by a
    /// launch of this segment (not a view, a segment input or output; another concatenation only into a contiguous slice when it
    /// is nestable, <see cref="IsNestableConcat"/>; a reshaped value into a contiguous slice, <see cref="TryPlanReshapedSlice"/>, or a strided one
    /// when its source stores through its strides, <see cref="TryPlanStridedReshapeSlice"/>), appears once, and its slice
    /// starts 256-byte aligned (16-byte for plain elementwise producers, which store scalars) and spans a multiple of 16 bytes per outer
    /// index, the alignment kernels may assume for vector loads and stores. Off with <c>SHARPLIGHT_NO_CONCAT_IN_PLACE=1</c>. The slice values get the concatenation output as
    /// their liveness root, so the output stays allocated from the first producer to the last reader of any slice.
    /// </summary>
    private void PlanConcatSlices(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConcatInPlace)
        {
            return;
        }

        var producers = new Dictionary<Value, Node>();
        var consumers = new Dictionary<Value, int>();
        var readers = new Dictionary<Value, List<(Node Node, int Index)>>();
        var stridedWriters = new HashSet<Value>();
        var batchStridedWriters = new HashSet<Value>();
        var halvesGroups = units.Where(u => u.Halves is not null).Select(u => u.Halves!.Value.Group).ToHashSet();
        foreach (var unit in units)
        {
            if (IsPlainElementwiseUnit(unit) && !halvesGroups.Contains(unit) && unit.SliceHead is null)
            {
                stridedWriters.UnionWith(unit.FusedOutputs ?? []);
            }

            // 2-D convolutions (LowerConv2d, every path: conv_dw, conv_narrow, conv_cm, conv_cl, conv_gemm and the split-K reduce)
            // store y through Y_GAP, alone or with their fused epilogue group.
            if (unit.Node is { Op.Name: "Conv" } conv && conv.Output.Rank == 4)
            {
                batchStridedWriters.Add(conv.Output);
            }
            else if (unit.ConvHead is not null)
            {
                batchStridedWriters.Add(unit.FusedOutputs![0]);
            }

            foreach (var node in unit.Nodes)
            {
                foreach (var output in node.Outputs)
                {
                    producers[output] = node;
                }

                for (int i = 0; i < node.Inputs.Length; i++)
                {
                    var input = node.Inputs[i];
                    consumers[input] = consumers.GetValueOrDefault(input) + 1;
                    if (!readers.TryGetValue(input, out var list))
                    {
                        readers[input] = list = [];
                    }

                    list.Add((node, i));
                }
            }
        }

        // Plain single-matmul units: the products of a split weight may store into their columns (#759).
        var plainMatMuls = units.Where(u => u.Node is { Op.Name: "MatMul" } && u.Fused is null && u.Absorbed is null && u.BiasAdd is null
                                            && u.Gathers is null && u.Halves is null && u.Dual is null && u.MatMulHead is null)
            .Select(u => u.Node!).ToHashSet();
        foreach (var unit in units)
        {
            foreach (var node in unit.Nodes)
            {
                if (node.Op.Name == "Concat" && !_channelsLastConcats.ContainsKey(node.Output) && !_channelsLastParts.ContainsKey(node.Output)
                    && !_convConcats.ContainsKey(node.Output))
                {
                    if (IsSplitProducts(node))
                    {
                        PlanSplitProductColumns(node, producers, consumers, plainMatMuls);
                    }

                    PlanConcatSlices(node, producers, consumers, readers, stridedWriters, batchStridedWriters);
                }
            }
        }
    }

    private void PlanConcatSlices(Node concat, Dictionary<Value, Node> producers, Dictionary<Value, int> consumers,
        Dictionary<Value, List<(Node Node, int Index)>> readers, HashSet<Value> stridedWriters, HashSet<Value> batchStridedWriters)
    {
        var y = concat.Output;
        int axis = concat.Attributes.Get<int>("axis");
        if (axis < 0)
        {
            axis += y.Rank;
        }

        bool contiguous = HasSlices(y, axis, batchStrided: false);
        bool strided = !contiguous && axis > 0 && StaticElements(y);
        if (!(contiguous || strided || HasSlices(y, axis, batchStrided: true)) || concat.Inputs.Any(i => i.Rank != y.Rank || i.Shape.Dims[axis].IsSymbolic))
        {
            return;
        }

        long inner = 1;
        for (int k = axis + 1; k < y.Rank; k++)
        {
            inner *= y.Shape.Dims[k].Fixed;
        }

        long rowBytes = inner * y.Type.ElementSize;
        long start = 0;
        foreach (var input in concat.Inputs)
        {
            long extent = input.Shape.Dims[axis].Fixed;
            long offset = start * rowBytes;
            long bytes = extent * rowBytes;
            start += extent;
            if (producers.TryGetValue(input, out var view) && view.Op.Name == "Permute")
            {
                TryPlanPermutedSlice(concat, input, view, offset, producers, consumers, stridedWriters);
                continue;
            }

            if (producers.TryGetValue(input, out var reshape) && reshape.Op.Name == "Reshape")
            {
                if (contiguous)
                {
                    TryPlanReshapedSlice(concat, input, reshape, offset, bytes, producers);
                }
                else if (strided)
                {
                    TryPlanStridedReshapeSlice(concat, input, reshape, offset, producers, consumers, stridedWriters);
                }

                continue;
            }

            bool produced = producers.TryGetValue(input, out var producer) && producer.Op.Category != OpCategory.View
                            && (producer.Op.Name != "Concat" || (contiguous && IsNestableConcat(producer, consumers)));
            // A plain fused elementwise kernel stores each element through the output's strides with scalar stores, so it fills a slice
            // strided along every outer axis at any element offset (the concatenation is its value's only reader).
            bool stridedWrite = !contiguous && produced && stridedWriters.Contains(input) && consumers.GetValueOrDefault(input) == 1
                                && !_channelsLastParts.ContainsKey(input) && StaticElements(input);
            // Resize and 2-D convolutions store dense batch items through the output's batch stride (one contiguous run per item).
            bool batchWriter = produced && !_channelsLastParts.ContainsKey(input)
                               && (s_batchStridedWriters.Contains(producer!.Op.Name) || batchStridedWriters.Contains(input));
            bool fits = contiguous ? HasSlices(input, axis, batchStrided: false)
                : stridedWrite || (batchWriter && input.Rank == 4
                  && readers[input].All(r => r.Node == concat || (r.Index == 0 && s_stridedReaders.Contains(r.Node.Op.Name)))
                  && HasSlices(input, axis, batchStrided: true) && (y.Shape.Dims[axis].Fixed - extent) * inner <= MaxConvOutputGap);
            // A plain fused elementwise kernel stores scalars, so its contiguous slice need only keep the 16-byte alignment readers check
            // for vector loads (RAFT's 2-channel flow after 254 channels of 65 x 120 starts 64-byte aligned, #538).
            bool aligned = stridedWrite ? bytes > 0
                : offset % (contiguous && produced && stridedWriters.Contains(input) ? 16 : 256) == 0 && bytes % 16 == 0 && bytes > 0;
            if (!produced || !fits || !aligned || input.Type != y.Type || _segmentOutputs.Contains(input) || _concatSlices.ContainsKey(input)
                || concat.Inputs.Count(i => i == input) != 1)
            {
                continue;
            }

            _concatSlices[input] = (y, offset, null);
            _concatSliceRoots.Add(y);
        }
    }

    /// <summary>
    /// A concatenation input that is a reshaped view of another value P (an RNN step state [B, H] as [1, 1, B, H] in the ONNX
    /// translator's bidirectional output, #527): in a contiguous slice P is computed densely in the slice's bytes, so the view of it
    /// is the slice and the concatenation copies nothing for it. P must be produced by a launch of this segment (not a view nor a
    /// concatenation), have the input's element count, static dims (or bound-1 outer ones), the output's type, no slice of its own and
    /// not be a segment output; any number of other readers may read it (the slice is dense).
    /// </summary>
    private void TryPlanReshapedSlice(Node concat, Value input, Node reshape, long offset, long bytes, Dictionary<Value, Node> producers)
    {
        var y = concat.Output;
        var source = reshape.Inputs[0];
        if (!producers.TryGetValue(source, out var producer) || producer.Op.Category == OpCategory.View || producer.Op.Name == "Concat"
            || source.Type != y.Type || source.Type.BlockSize != 1 || source.Type.IsQuantized || input.Type != y.Type
            || source.Shape.Dims.Any(d => d.IsSymbolic && Bound(d) != 1) || input.Shape.Dims.Any(d => d.IsSymbolic && Bound(d) != 1)
            || BoundShape(source.Shape).Aggregate(1L, (a, b) => a * b) != BoundShape(input.Shape).Aggregate(1L, (a, b) => a * b)
            || offset % 256 != 0 || bytes % 16 != 0 || bytes <= 0 || _segmentOutputs.Contains(input) || _segmentOutputs.Contains(source)
            || _concatSlices.ContainsKey(source) || _concatSlices.ContainsKey(input) || _channelsLastParts.ContainsKey(source)
            || _channelsLastParts.ContainsKey(input) || concat.Inputs.Count(i => i == input) != 1)
        {
            return;
        }

        _concatSlices[source] = (y, offset, null);
        _denseConcatSlices.Add(source);
        _concatSliceRoots.Add(y);
    }

    /// <summary>
    /// A concatenation input of a strided slice (not contiguous, static elements) that is a reshaped view of a value P whose producer
    /// stores every element through its output's strides (<see cref="s_stridedOutputWriters"/> or a plain fused elementwise kernel):
    /// P is computed in the slice through the slice's strides as seen through the reshape, so the view of it is the slice (RAFT's
    /// correlation lookups: four grid_sample outputs [7800, 1, 9, 9] viewed as [1, 65, 120, 81] and concatenated along the last axis
    /// into 324-value rows, #538). P and the view must each have one reader, fully static shapes and the output's type, and the reshape
    /// must be expressible as a view of the slice (PyTorch view rules, <see cref="ViewReshape"/>) that maps back onto it.
    /// </summary>
    private void TryPlanStridedReshapeSlice(Node concat, Value input, Node reshape, long offset, Dictionary<Value, Node> producers,
        Dictionary<Value, int> consumers, HashSet<Value> stridedWriters)
    {
        var y = concat.Output;
        var source = reshape.Inputs[0];
        if (!producers.TryGetValue(source, out var producer) || producer.Op.Category == OpCategory.View
            || !(stridedWriters.Contains(source) || (s_stridedOutputWriters.Contains(producer.Op.Name) && source.Rank == 4 && source.Type == DataType.F32))
            || source.Type != y.Type || input.Type != y.Type || !StaticElements(y) || new[] { source, input, y }.Any(v => v.Shape.Dims.Any(d => d.IsSymbolic))
            || consumers.GetValueOrDefault(source) != 1 || consumers.GetValueOrDefault(input) != 1 || concat.Inputs.Count(i => i == input) != 1
            || _segmentOutputs.Contains(input) || _segmentOutputs.Contains(source) || _concatSlices.ContainsKey(source) || _concatSlices.ContainsKey(input)
            || _channelsLastParts.ContainsKey(source) || _channelsLastParts.ContainsKey(input))
        {
            return;
        }

        var yShape = BoundShape(y.Shape);
        var slice = new TensorRef(null!, offset, y.Type, BoundShape(input.Shape), TensorRef.DenseStrides(yShape), null);
        long[] strides;
        try
        {
            strides = ViewReshape(slice, BoundShape(source.Shape), null).Strides;
            var back = ViewReshape(slice with { Shape = BoundShape(source.Shape), Strides = strides }, slice.Shape, null);
            if (Enumerable.Range(0, slice.Rank).Any(k => slice.Shape[k] != 1 && back.Strides[k] != slice.Strides[k]))
            {
                return;
            }
        }
        catch (NotSupportedException)
        {
            return;
        }

        _concatSlices[source] = (y, offset, strides);
        _concatSliceRoots.Add(y);
    }

    /// <summary>
    /// True when the concatenation <paramref name="inner"/> may itself be computed in a contiguous slice of the concatenation reading
    /// it (#527: the ONNX translator's per-step direction concatenations inside the time concatenation of a bidirectional RNN, and
    /// <c>ConcatMany</c>'s chunks of more than 64 inputs): the outer concatenation is its only reader, it is lowered by the plain
    /// concatenation path (not channels-last, not read by convs as parts, not over a symbolic axis 0) and has no permuted input
    /// computed in place (those write a segment output's write group, <see cref="TryPlanPermutedSlice"/>). Its own inputs then go
    /// into its slices, which lie in the outer output.
    /// </summary>
    private bool IsNestableConcat(Node inner, Dictionary<Value, int> consumers)
    {
        var v = inner.Output;
        int axis = inner.Attributes.Get<int>("axis");
        if (axis < 0)
        {
            axis += v.Rank;
        }

        return consumers.GetValueOrDefault(v) == 1 && !_channelsLastConcats.ContainsKey(v) && !_channelsLastParts.ContainsKey(v)
               && !_convConcats.ContainsKey(v) && !(axis == 0 && v.Shape.Dims[0].IsSymbolic)
               && !inner.Inputs.Any(_permutedSliceInputs.ContainsKey);
    }

    /// <summary>
    /// A concatenation input that is a permutation of another value P (MultiHeadAttention's present key: the rotary output
    /// [B, S, H, D] permuted to [B, H, S, D] after the past keys, #437): P is computed in the slice, through the slice's strides
    /// permuted back, so the permutation is a view of the slice and the concatenation copies only its other inputs. P qualifies
    /// when it is the only reader of P and of the permuted value, has a static shape and the output's type, is no segment output, and
    /// is written element by element through its strides: by a plain elementwise kernel, or as a concatenation whose inputs all are
    /// such kernels' slices and whose own axis keeps P's dense strides from there on (its slices' byte offsets assume them).
    /// </summary>
    private void TryPlanPermutedSlice(Node concat, Value input, Node view, long offset, Dictionary<Value, Node> producers,
        Dictionary<Value, int> consumers, HashSet<Value> stridedWriters)
    {
        var y = concat.Output;
        var source = view.Inputs[0];
        int[] perm = view.Attributes.Get<int[]>("perm");
        if (_concatSlices.ContainsKey(y) || _concatSlices.ContainsKey(source) || _segmentOutputs.Contains(input) || _segmentOutputs.Contains(source)
            || source.Rank != y.Rank || perm.Length != y.Rank || source.Type != y.Type || !StaticElements(source) || !StaticElements(y)
            || consumers.GetValueOrDefault(input) != 1 || consumers.GetValueOrDefault(source) != 1 || concat.Inputs.Count(i => i == input) != 1
            || _channelsLastParts.ContainsKey(source) || _channelsLastParts.ContainsKey(input) || !producers.TryGetValue(source, out var producer))
        {
            return;
        }

        // Output axis i of the view is source axis perm[i], so source axis perm[i] steps by the output's stride i.
        var outputStrides = TensorRef.DenseStrides(BoundShape(y.Shape));
        var strides = new long[y.Rank];
        for (int i = 0; i < perm.Length; i++)
        {
            strides[perm[i]] = outputStrides[i];
        }

        bool written = stridedWriters.Contains(source);
        Value[] writers = [source];
        if (!written && producer.Op.Name == "Concat")
        {
            int axis = producer.Attributes.Get<int>("axis");
            if (axis < 0)
            {
                axis += source.Rank;
            }

            var dense = TensorRef.DenseStrides(BoundShape(source.Shape));
            written = producer.Inputs.All(i => _concatSlices.TryGetValue(i, out var slice) && slice.Concat == source && slice.Strides is null && stridedWriters.Contains(i))
                      && Enumerable.Range(axis, source.Rank - axis).All(k => strides[k] == dense[k]);
            writers = [.. producer.Inputs];
        }

        if (!written)
        {
            return;
        }
        _concatSlices[source] = (y, offset, strides);
        _concatSliceRoots.Add(y);
        _permutedSliceInputs[input] = writers;
    }

    /// <summary>
    /// Elements between the end of one batch item of the conv output <paramref name="y"/> and the start of the next: 0 for a dense
    /// output, the other channels of the concatenation for a batch-strided slice (<see cref="PlanConcatSlices(List{LoweringUnit})"/>).
    /// </summary>
    private static long ConvOutputGap(TensorRef y)
    {
        long item = y.Shape[1] * y.Shape[2] * y.Shape[3];
        if (y.Shape[0] <= 1 || y.Strides[0] == item)
        {
            return 0;
        }

        if (y.Strides[0] < item || y.Strides[0] - item > MaxConvOutputGap
            || (y.Shape[3] > 1 && y.Strides[3] != 1) || (y.Shape[2] > 1 && y.Strides[2] != y.Shape[3])
            || (y.Shape[1] > 1 && y.Strides[1] != y.Shape[2] * y.Shape[3]))
        {
            throw new InvalidOperationException($"Conv output strides [{string.Join(", ", y.Strides)}] are not dense per batch item.");
        }

        return y.Strides[0] - item;
    }

    /// <summary>
    /// True for a fused elementwise group lowered by itself (<see cref="EmitElementwiseKernel"/>): no row norm, product, convolution
    /// or expert sum computed in its kernel.
    /// </summary>
    private static bool IsPlainElementwiseUnit(LoweringUnit unit)
        => unit is { Fused: not null, NormTail: null, NormHead: null, Dual: null, ConvHead: null, MatMulHead: null, ExpertSum: null, Halves: null };

    /// <summary>
    /// True when <paramref name="v"/> holds plain elements with a static shape but for the outermost axis (a dynamic batch, laid out
    /// at its bound like every tensor of the segment).
    /// </summary>
    private static bool StaticElements(Value v)
        => v.Type.BlockSize == 1 && !v.Type.IsQuantized && v.Rank >= 2 && v.Shape.Dims.Skip(1).All(d => !d.IsSymbolic);

    /// <summary>
    /// True when slices of <paramref name="v"/> along <paramref name="axis"/> are contiguous: plain elements, every axis before it
    /// of extent 1 (a symbolic outermost axis counts when its bound is 1, e.g. a dynamic batch compiled for batch 1), the axis
    /// itself and every later one static. With <paramref name="batchStrided"/> the outermost axis (before the concatenation
    /// axis) may have any extent: each outer index then holds one contiguous run of the slice.
    /// </summary>
    private bool HasSlices(Value v, int axis, bool batchStrided)
    {
        if (v.Type.BlockSize != 1 || v.Type.IsQuantized || axis >= v.Rank || (batchStrided && axis == 0))
        {
            return false;
        }

        for (int k = 0; k < v.Rank; k++)
        {
            var d = v.Shape.Dims[k];
            bool ok = k == 0 && batchStrided ? true
                : k < axis ? Bound(d) == 1 && (!d.IsSymbolic || k == 0)
                : !d.IsSymbolic;
            if (!ok)
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// The slice of the concatenation output that <paramref name="v"/> is computed in (allocating the output on first use): the
    /// output's strides, so dense when the axes before the concatenation axis have extent 1.
    /// </summary>
    private TensorRef ConcatSlice(Value v, (Value Concat, long ByteOffset, long[]? Strides) slice)
    {
        var y = Produce(slice.Concat);
        if (slice.Strides is not null && _segmentOutputs.Contains(slice.Concat))
        {
            _sliceWriteGroups.TryAdd(y.Buffer, new object());
        }

        return y with
        {
            ByteOffset = y.ByteOffset + slice.ByteOffset, Type = v.Type, Shape = BoundShape(v.Shape), Symbol = v.Shape.Symbol,
            Strides = slice.Strides ?? (_denseConcatSlices.Contains(v) ? TensorRef.DenseStrides(BoundShape(v.Shape)) : y.Strides),
        };
    }

    /// <summary>True when <paramref name="src"/> already is the slice of the concatenation output <paramref name="y"/> at <paramref name="byteOffset"/>.</summary>
    private static bool IsConcatSlice(TensorRef src, TensorRef y, long byteOffset)
    {
        if (src.Buffer != y.Buffer || src.ByteOffset != y.ByteOffset + byteOffset || src.Rank != y.Rank)
        {
            return false;
        }

        for (int k = 0; k < src.Rank; k++)
        {
            if (src.Shape[k] != 1 && src.Strides[k] != y.Strides[k])
            {
                return false;
            }
        }

        return true;
    }
}
