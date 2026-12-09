using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Reduced-precision convolutions over channels-last 16-bit activations (conv_cl.slang): f16 where the device has f16 matrices,
/// else (or with <see cref="ActivationPrecision.BFloat16"/>) bf16 where it has bf16 ones, f32 accumulation. The activations are in the channels-last layout,
/// written by their producer (<see cref="ScaledOutputFor"/>'s plain form, #575) or else staged once (conv_cl_stage), so the implicit GEMM loads 8 channels of an input pixel with one 16-byte load and one bounds check instead
/// of converting and addressing every value (conv_cm); the constant weights are converted and reordered tap-major on the host.
/// A channel concatenation read only by such a convolution (the stacked frame windows of a causal 3-D convolution, the skip
/// connections of a UNet) is not materialized: each part is staged straight into its channel range of the convolution's input
/// (<see cref="PlanChannelsLastConcats"/>). Strict precision keeps conv_cm's f32-equivalent forms. Fast matrix precision
/// (<see cref="MatrixPrecision.Fast"/>) runs the scaled form (<c>SCALED</c>): f16 items scaled by a power of two each, with one
/// exponent byte per item in a side tensor, rescaled per K step and 16-pixel block in the kernel, so the products keep TF32's range
/// (the f32 weights are the hi halves of <see cref="SplitWeights"/>); its inputs are always staged by the convolution itself.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// The conv_cl configuration: the 16-bit type of the operands and the tile (subgroup rows and columns of 64 output channels x
    /// <see cref="FragN"/> 16-pixel fragments each).
    /// </summary>
    private readonly record struct ConvChannelsLastForm(DataType Type, int WarpsM, int WarpsN, int FragN, int TileK, bool Scaled = false)
    {
        /// <summary>Shared operand buffers: two for 32-value K steps, one for 64 (<c>CL_SINGLE</c>).</summary>
        public int Buffers => TileK == 64 ? 1 : 2;

        public long TileRows => WarpsM * ConvMatrixWarpRows;

        public long TileColumns => WarpsN * FragN * 16L;
    }

    /// <summary>Most parts of a concatenated input conv_cl reads in place (<c>X_PARTS</c>).</summary>
    private const int ConvChannelsLastMaxParts = 4;

    /// <summary>
    /// Concatenations lowered as channels-last 16-bit stagings of their parts, with their type and whether the convolution reads the
    /// parts in place (see <see cref="PlanChannelsLastConcats"/>).
    /// </summary>
    private readonly Dictionary<Value, (DataType Type, bool InPlace)> _channelsLastConcats = [];

    /// <summary>Parts of those concatenations (or of their parts) that the unit producing them stages, by value.</summary>
    private readonly Dictionary<Value, ChannelsLastSlot> _channelsLastParts = [];

    /// <summary>
    /// Where a part is staged: the concatenation's output, the value whose channels-last tensor holds it (the output, or the part for
    /// concatenations read in place), its type, and the part's channel and batch offsets there.
    /// </summary>
    private readonly record struct ChannelsLastSlot(Value Concat, Value Owner, DataType Type, long Channel, long Batch);

    /// <summary>The own channels-last tensors of parts read in place, by part.</summary>
    private readonly Dictionary<Value, TensorRef> _channelsLastOwned = [];

    /// <summary>
    /// Parts of concatenations read in place that are another value or slices of it (through Slice and After), with that value (a
    /// causal convolution's windows repeat a one-frame chunk).
    /// </summary>
    private readonly Dictionary<Value, Value> _channelsLastViews = [];

    /// <summary>The (source, concatenation output) pairs of <see cref="_channelsLastViews"/>: the copy of the source must outlive the concatenation's reader.</summary>
    private readonly List<(Value Source, Value Concat)> _channelsLastViewReads = [];

    /// <summary>Values whose parts are read from one channels-last copy (they cover the value at least once).</summary>
    private readonly HashSet<Value> _channelsLastSources = [];

    /// <summary>The channels-last copies of <see cref="_channelsLastSources"/>, while their values live.</summary>
    private readonly Dictionary<Value, TensorRef> _channelsLastCopies = [];

    /// <summary>The parts a convolution reads in place for a concatenated input, by the concatenation's output.</summary>
    private readonly Dictionary<Value, List<TensorRef>> _channelsLastInputs = [];

    /// <summary>
    /// Staged channels-last inputs (and exponent bytes of the scaled form) of concatenations read from their parts
    /// (<see cref="PlanConvConcatInputs"/>), by concatenation output, type and form: the conv readers after the first reuse them.
    /// </summary>
    private readonly Dictionary<(Value Concat, DataType Type, bool Scaled), (TensorRef X, TensorRef? Exponents)> _convConcatStaged = [];

    /// <summary>Values that scaled conv_cl convolutions read as their whole input (not a concatenation read from its parts), with those convolutions.</summary>
    private readonly Dictionary<Value, List<Node>> _scaledConvInputs = [];

    /// <summary>Those of <see cref="_scaledConvInputs"/> that nothing else reads (nor the segment's outputs): their f32 form is not needed.</summary>
    private readonly HashSet<Value> _scaledConvInputsOnly = [];

    /// <summary>
    /// The scaled channels-last forms (f16 items and exponent bytes) of <see cref="_scaledConvInputs"/>, written once per value while it
    /// lives (#542): by the conv_cl convolution producing it (<see cref="ScaledOutputFor"/>), else by the first reader's stage.
    /// </summary>
    private readonly Dictionary<Value, (TensorRef X, TensorRef Exponents)> _scaledStaged = [];

    /// <summary>
    /// Values that plain conv_cl convolutions (reduced precision) read as their whole input, with the 16-bit type all of them read
    /// (#575); values whose readers disagree on the type are left out.
    /// </summary>
    private readonly Dictionary<Value, (DataType Type, List<Node> Readers)> _plainConvInputs = [];

    /// <summary>Those of <see cref="_plainConvInputs"/> that nothing else reads (nor the segment's outputs): their f32 form is not needed.</summary>
    private readonly HashSet<Value> _plainConvInputsOnly = [];

    /// <summary>
    /// The plain channels-last 16-bit forms of <see cref="_plainConvInputs"/>, written once per value while it lives (#575): by its
    /// producer (<see cref="ScaledOutputFor"/>'s plain form: conv_cl, conv_cm, conv_dw, pool, resize), else by the first reader's stage.
    /// </summary>
    private readonly Dictionary<Value, TensorRef> _plainStaged = [];

    /// <summary>
    /// Values whose producer may write their channel range of a concatenation staged range by range (<see cref="_channelsLastConcats"/>,
    /// not read in place; #575, <see cref="ScaledOutputFor"/>), with the range's slot and the parts it covers: a part the concatenation
    /// reads once, or the value whose channel slices consecutive parts are (C2f's Split). The covered parts' plain conv_cl readers of the
    /// same type then read their range as their input (C2f's bottleneck inputs).
    /// </summary>
    private readonly Dictionary<Value, (ChannelsLastSlot Slot, Value[] Parts)> _plainConcatParts = [];

    /// <summary>Those of <see cref="_plainConcatParts"/> read only through the concatenation and by plain conv_cl convolutions: y is not needed.</summary>
    private readonly HashSet<Value> _plainConcatPartsOnly = [];

    /// <summary>Parts covered by a range their producer (or their source's) wrote: the concatenation does not stage them.</summary>
    private readonly HashSet<Value> _plainConcatWritten = [];

    /// <summary>The channels-last 16-bit weights [O, KH·KW·CG] (tap-major) of each constant conv weight, by weight and type.</summary>
    private readonly Dictionary<(Value Weight, DataType Type), TensorRef> _channelsLastWeights = [];

    /// <summary>Shared memory of conv_cl: the buffers of both operand tiles (the epilogue reuses the A tiles).</summary>
    private static long ConvChannelsLastSharedBytes(ConvChannelsLastForm form)
        => form.Buffers * (form.TileRows + form.TileColumns) * (form.TileK + 8) * 2 + (form.Scaled ? ((form.Buffers + 1) * form.TileColumns / 16 + form.TileRows) * 4 : 0);

    /// <summary>
    /// True when the scaled form's 16-pixel blocks lie within one subgroup, at most four per subgroup (B_ITEMS = TBN·KG / NT a
    /// multiple of KG / 2 up to 2·KG, i.e. FragN / WarpsM a whole number from 1 to 4).
    /// </summary>
    private static bool ConvChannelsLastScaledFits(ConvChannelsLastForm form) => form.FragN % form.WarpsM == 0 && form.FragN / form.WarpsM is >= 1 and <= 4;

    /// <summary>True when the A tiles hold the epilogue's row of f32 results of every subgroup (16 x FragN * 16 values each).</summary>
    private static bool ConvChannelsLastEpilogueFits(ConvChannelsLastForm form)
        => form.Buffers * form.TileRows * (form.TileK + 8) * 2 >= form.WarpsM * form.WarpsN * form.FragN * 1024L;

    /// <summary>
    /// K per step of conv_cl: 32 with two shared buffers on CUDA C++ targets, 64 with one elsewhere, where the two buffers of 64-value
    /// steps exceed the 48 KB a Vulkan compute shader gets on NVIDIA (benchmarks.md section §CONV: on CUDA the 32-value form is 3-11 %
    /// faster for SeedVR2's convolutions, on Vulkan the 64-value form 2-8 % for all measured shapes).
    /// </summary>
    private int ConvChannelsLastTileK => _compiler.CompilesCuda(_opt.Target) ? 32 : 64;

    /// <summary>
    /// Outputs (values per launch) up to which the scaled form's 64-value steps split K down to 128 per part, as the 32-value form
    /// does, instead of 256: their reduction is cheap, and the small maps need the parallelism (mobilenetv2 / yolov10n / resnet50 at
    /// batch 1); larger outputs (resnet50's at batch 8) lose more to the reduction than they gain (benchmarks §249, RTX PRO 4500).
    /// </summary>
    private const long ConvChannelsLastScaledSmallSplitOutputs = 3L << 16;

    /// <summary>
    /// K per step of the scaled form: 64 with one buffer (<c>CL_SINGLE</c>; half the per-step block exponents and factors per K,
    /// benchmarks §249) for reductions of at least 64 values where its tile fits, else the plain form's.
    /// <c>SHARPLIGHT_CONV_CL_SCALED_TBK=32|64</c> forces one.
    /// </summary>
    private int ConvChannelsLastScaledTileK(ConvChannelsLastForm form, long k)
    {
        if (DiagnosticSwitches.ConvChannelsLastScaledTileK is int forced)
        {
            return forced;
        }

        var wide = form with { TileK = 64 };
        return k >= 64 && ConvChannelsLastSharedBytes(wide) <= _opt.MaxSharedMemory && ConvChannelsLastEpilogueFits(wide) && ConvChannelsLastScaledFits(wide)
            ? 64 : form.TileK;
    }

    /// <summary>
    /// The conv_cl form of convolution <paramref name="n"/>, or null when it does not apply: reduced precision (or fast matrix
    /// precision with f32 constant weights and f16 matrices: the scaled form, whose tile keeps FragN / WarpsM whole), 16-bit matrices
    /// with 32-lane subgroups, a constant float weight, channel groups of whole 8-value items, at least
    /// <see cref="ConvMatrixMinChannels"/> outputs per group and <see cref="ConvMatrixMinColumns"/> output pixels; not depthwise
    /// and not narrow (those have their own kernels). Decided on the graph alone, so the concatenation planning and the
    /// lowering agree.
    /// </summary>
    private ConvChannelsLastForm? ChooseConvChannelsLast(Node n)
    {
        // Fast matrix precision: the scaled f16 form, for the convs conv_cm's scaled form (PARTS 4, HI_ONLY) would take (by default on
        // CUDA only, benchmarks §227: on NVIDIA Vulkan it wins at resnet50 b8 and loses up to 37 % elsewhere, §265).
        bool scaled = !_opt.Compile.AllowReducedPrecision && FastMatrixProducts && (DiagnosticSwitches.ConvChannelsLastScaled ?? _compiler.CompilesCuda(_opt.Target))
                      && _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16) && _opt.Compile.SplitHalfMatMul
                      && DiagnosticSwitches.ConvSplitHalf && !DiagnosticSwitches.ConvNoTapMajor && n.Inputs.Length > 1 && n.Inputs[1].Type == DataType.F32;
        if ((!_opt.Compile.AllowReducedPrecision && !scaled) || !DiagnosticSwitches.ConvChannelsLast || DiagnosticSwitches.ConvNoMatrix || _opt.SubgroupSize != 32
            || SmallFragments || n.Inputs[0].Rank != 4 || n.Inputs[1].Rank != 4 || UseConvInt8(n))
        {
            return null;
        }

        DataType? type = scaled ? DataType.F16
            : HalfActivations && _opt.Has(DeviceFeatures.MatrixF16) && _opt.Has(DeviceFeatures.Float16) ? DataType.F16
            : _opt.Has(DeviceFeatures.MatrixBF16) && _opt.Has(DeviceFeatures.BFloat16) ? DataType.BF16 : null;
        var x = n.Inputs[0];
        var w = n.Inputs[1];
        if (type is null || w.Kind is not (ValueKind.Weight or ValueKind.Constant) || w.Type != DataType.F32 && w.Type != DataType.F16 && w.Type != DataType.BF16
            || x.Type != DataType.F32 && x.Type != DataType.F16 && x.Type != DataType.BF16 || x.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
            || w.Shape.Dims.Any(d => d.IsSymbolic))
        {
            return null;
        }

        long groups = n.Attributes.Get("groups", 1L);
        long channels = x.Shape[1].Fixed;
        long outputs = w.Shape[0].Fixed;
        long channelsPerGroup = w.Shape[1].Fixed;
        long outputsPerGroup = outputs / groups;
        bool depthwise = groups == channels && channelsPerGroup == 1;
        bool narrow = groups == 1 && outputs <= ConvNarrowMaxOutputs && !DiagnosticSwitches.NoNarrowConv;
        long columns = Bound(x.Shape[0]) * n.Output.Shape[2].Fixed * n.Output.Shape[3].Fixed;
        // The scaled form indexes its exponent bytes (one per 8 input values) with 32-bit integers.
        bool exponentsFit = !scaled || Bound(x.Shape[0]) * channels * x.Shape[2].Fixed * x.Shape[3].Fixed / 8 < int.MaxValue;
        if (depthwise || narrow || channelsPerGroup % 8 != 0 || outputsPerGroup < ConvMatrixMinChannels || columns < ConvMatrixMinColumns || !exponentsFit)
        {
            return null;
        }

        int warpsM = outputsPerGroup >= 2 * ConvMatrixWarpRows ? 2 : 1;
        long Tiles(int tileWarpsM, int fragN) => (columns + fragN * 32 - 1) / (fragN * 32)
            * ((outputsPerGroup + tileWarpsM * ConvMatrixWarpRows - 1) / (tileWarpsM * ConvMatrixWarpRows)) * groups;
        // 128-pixel tiles, or 64 when those would not fill the device (small maps at batch 1).
        var form = new ConvChannelsLastForm(type, warpsM, 2, Tiles(warpsM, 4) < TargetWorkgroups ? 2 : 4, ConvChannelsLastTileK, scaled);
        if (scaled)
        {
            form = form with { TileK = ConvChannelsLastScaledTileK(form, channelsPerGroup * w.Shape[2].Fixed * w.Shape[3].Fixed) };
        }
        else if (DiagnosticSwitches.ConvChannelsLastSmallTiles)
        {
            // Plain form, grids that still would not fill the device (#906): 32-pixel tiles of one subgroup row, and where fewer than
            // a quarter of the target remain, 32-value K steps (double-buffered), which split K at a quarter of the 64-value steps' K
            // (ChooseConvMatrixSplit wants 4 steps per part) and pad short reductions less. mobilenetv2 / yolov10n / resnet50 at
            // batch 1 on the RTX 4090 (Vulkan): 22-30 % faster; the 32-value steps cost resnet50 at batch 8 4 % on its 208-tile
            // 7x7 maps (benchmarks/906.md).
            if (Tiles(form.WarpsM, form.FragN) < TargetWorkgroups)
            {
                form = form with { FragN = 1 };
            }

            if (Tiles(form.WarpsM, form.FragN) < TargetWorkgroups)
            {
                form = form with { WarpsM = 1 };
            }

            if (Tiles(form.WarpsM, form.FragN) < TargetWorkgroups / 4)
            {
                form = form with { TileK = 32 };
            }
        }

        if (DiagnosticSwitches.ConvChannelsLastTile is [int tileWarpsM, int tileWarpsN, int tileFragN, ..] tile)
        {
            form = form with { WarpsM = tileWarpsM, WarpsN = tileWarpsN, FragN = tileFragN, TileK = tile.Length > 3 ? tile[3] : form.TileK };
        }

        return ConvChannelsLastSharedBytes(form) <= _opt.MaxSharedMemory && ConvChannelsLastEpilogueFits(form) && (!scaled || ConvChannelsLastScaledFits(form))
            ? form : null;
    }

    /// <summary>
    /// Marks the channel concatenations (rank 4, axis 1) whose only reader is a conv_cl convolution's input and whose parts are
    /// floats of whole 8-channel items, so they are not copied as such:
    /// <list type="bullet">
    /// <item>Two to four parts of one shape into a one-group convolution (the stacked frame windows of a causal 3-D convolution):
    /// the convolution reads the parts in place (<c>X_PARTS</c>), each a channels-last 16-bit tensor. A part that is a slice of a
    /// value the parts of these concatenations cover at least once in total (the frames of a chunk, which the windows of a causal
    /// convolution's pieces take one tap after the other) is a view of that value's channels-last copy, staged once
    /// (<see cref="_channelsLastSources"/>); any other part is staged into a tensor of its own.</item>
    /// <item>Otherwise the output is one channels-last 16-bit tensor and each part is staged into its channel range.</item>
    /// </list>
    /// A part that is the only output read of a single-node unit converting or gathering other tensors (a Cast between float types,
    /// a Concat along the batch axis, e.g. a causal convolution's cached frames and the chunk's frames) is staged by that unit from
    /// its own inputs (<see cref="_channelsLastParts"/>), so neither the converted nor the gathered tensor is materialized.
    /// </summary>
    private void PlanChannelsLastConcats(List<LoweringUnit> units)
    {
        var readers = new Dictionary<Value, List<(Node Node, int Index)>>();
        var concats = new List<Node>();
        var singleNodeUnits = new Dictionary<Value, Node>();
        var producers = new Dictionary<Value, Node>();
        foreach (var unit in units)
        {
            if (unit.Node is { Outputs: [var value] } single && unit.Fused is null && unit.Dual is null && unit.ConvHead is null)
            {
                singleNodeUnits[value] = single;
            }
            else if (unit.Fused is [{ Outputs: [var fusedValue] } only] && unit.FusedOutputs is [var output] && output == fusedValue && unit.NormTail is null
                     && unit.NormHead is null)
            {
                singleNodeUnits[fusedValue] = only;
            }

            foreach (var node in unit.Nodes)
            {
                foreach (var output in node.Outputs)
                {
                    producers[output] = node;
                }

                for (int i = 0; i < node.Inputs.Length; i++)
                {
                    if (!readers.TryGetValue(node.Inputs[i], out var list))
                    {
                        readers[node.Inputs[i]] = list = [];
                    }

                    list.Add((node, i));
                }

                if (node.Op.Name == "Concat")
                {
                    concats.Add(node);
                }
            }
        }

        var unitOf = new Dictionary<Value, LoweringUnit>();
        foreach (var unit in units)
        {
            foreach (var output in unit.Nodes.SelectMany(node => node.Outputs))
            {
                unitOf[output] = unit;
            }
        }

        var coverage = new Dictionary<Value, long>();
        foreach (var concat in concats)
        {
            var y = concat.Output;
            int axis = concat.Attributes.Get<int>("axis");
            if (y.Rank != 4 || (axis != 1 && axis != -3) || _segmentOutputs.Contains(y) || !readers.TryGetValue(y, out var uses) || uses.Count != 1
                || uses[0] is not ({ Op.Name: "Conv" }, 0) || ChooseConvChannelsLast(uses[0].Node) is not { Scaled: false } form
                || concat.Inputs.Any(i => i.Rank != 4 || i.Shape[1].IsSymbolic || i.Shape[1].Fixed % 8 != 0 || i.Type.IsQuantized))
            {
                continue;
            }

            var first = concat.Inputs[0].Shape;
            bool inPlace = concat.Inputs.Length is >= 2 and <= ConvChannelsLastMaxParts && uses[0].Node.Attributes.Get("groups", 1L) == 1
                           && concat.Inputs.All(i => i.Shape.Dims.SequenceEqual(first.Dims))
                           && !(DiagnosticSwitches.ConvChannelsLastProducers && ProducersWriteAllParts(concat, readers, producers, unitOf));
            _channelsLastConcats[y] = (form.Type, inPlace);
            long channel = 0;
            foreach (var part in concat.Inputs)
            {
                var slot = inPlace ? new ChannelsLastSlot(y, part, form.Type, 0, 0) : new ChannelsLastSlot(y, y, form.Type, channel, 0);
                if (!PlanChannelsLastPart(part, slot, readers, singleNodeUnits) && inPlace && ViewSource(part, producers) is { } source)
                {
                    _channelsLastViews[part] = source;
                    _channelsLastViewReads.Add((source, y));
                    coverage[source] = coverage.GetValueOrDefault(source) + part.Shape.Dims.Aggregate(1L, (a, d) => a * Bound(d));
                }

                channel += part.Shape[1].Fixed;
            }

            if (!inPlace && DiagnosticSwitches.ConvChannelsLastProducers)
            {
                PlanPlainConcatParts(concat, form.Type, readers, producers);
            }
        }

        foreach (var (source, elements) in coverage)
        {
            if (elements >= source.Shape.Dims.Aggregate(1L, (a, d) => a * Bound(d)) && source.Rank == 4
                && (source.Type == DataType.F32 || source.Type == DataType.F16 || source.Type == DataType.BF16))
            {
                _channelsLastSources.Add(source);
            }
        }
    }

    /// <summary>
    /// True when the producers of all of <paramref name="concat"/>'s parts (or of the values whose channel slices they are) store a
    /// plain channels-last output (<see cref="PlanPlainConcatParts"/>), so staging the parts into the concatenation's channel ranges
    /// copies nothing; read in place, the parts would be copied (and staged again where their strides differ: a C2f block's Split
    /// halves have the source's pixel stride). Planning only (#575).
    /// </summary>
    private bool ProducersWriteAllParts(Node concat, Dictionary<Value, List<(Node Node, int Index)>> readers, Dictionary<Value, Node> producers,
        Dictionary<Value, LoweringUnit> unitOf)
    {
        long channels = 0;
        foreach (var (target, channel, covered) in ScaledConcatTargets(concat, producers))
        {
            bool whole = covered is [var single] && single == target
                         || covered.Sum(p => p.Shape[1].Fixed) == target.Shape[1].Fixed && covered.All(p => p != target);
            if (!whole || channel % 8 != 0 || target.Shape[1].IsSymbolic || target.Shape[1].Fixed % 8 != 0
                || covered.Any(p => readers[p].Count(u => u.Node == concat) != 1) || !WritesScaledOutput(target, unitOf, plain: true))
            {
                return false;
            }

            channels += target.Shape[1].Fixed;
        }

        return channels == concat.Output.Shape[1].Fixed;
    }

    /// <summary>
    /// Plans the values whose producers write their channel range of <paramref name="concat"/>'s channels-last form
    /// (<see cref="_plainConcatParts"/>, #575): each part the concatenation reads once and nothing stages in place, or the value whose
    /// channel slices consecutive such parts are when they cover all its channels (<see cref="ScaledConcatTargets"/>, without #574's overlap).
    /// </summary>
    private void PlanPlainConcatParts(Node concat, DataType type, Dictionary<Value, List<(Node Node, int Index)>> readers, Dictionary<Value, Node> producers)
    {
        foreach (var (target, channel, covered) in ScaledConcatTargets(concat, producers))
        {
            bool whole = covered is [var single] && single == target
                         || covered.Sum(p => p.Shape[1].Fixed) == target.Shape[1].Fixed && covered.All(p => p != target);
            if (!whole || channel % 8 != 0 || target.Shape[1].IsSymbolic || target.Shape[1].Fixed % 8 != 0 || _plainConcatParts.ContainsKey(target)
                || covered.Any(p => _channelsLastParts.ContainsKey(p) || readers[p].Count(u => u.Node == concat) != 1))
            {
                continue;
            }

            _plainConcatParts[target] = (new ChannelsLastSlot(concat.Output, concat.Output, type, channel, 0), covered);
        }
    }

    /// <summary>The value <paramref name="part"/> is a slice of (through Slice and After), or <paramref name="part"/> itself.</summary>
    private static Value ViewSource(Value part, Dictionary<Value, Node> producers)
    {
        while (producers.TryGetValue(part, out var producer) && producer.Op.Name is "Slice" or "After")
        {
            part = producer.Inputs[0];
        }

        return part;
    }

    /// <summary>
    /// Keeps the values whose channels-last copies the planned concatenations read (<see cref="_channelsLastSources"/>) alive until
    /// the last convolution reading them (the copy is released with its value, see <see cref="ReleaseRootScratch"/>), and the
    /// concatenations whose channel ranges plain conv_cl convolutions read as their parts' input until those (#575).
    /// </summary>
    private void ExtendChannelsLastSources()
    {
        // Concatenation parts whose plain conv_cl readers may read the part's channel range of the concatenation (#575).
        foreach (var (slot, parts) in _plainConcatParts.Values)
        {
            var root = RootOf(slot.Concat);
            foreach (var part in parts)
            {
                if (_plainConvInputs.ContainsKey(part) && _lastUse.TryGetValue(RootOf(part), out int last) && _lastUse.TryGetValue(root, out int current) && last > current)
                {
                    _lastUse[root] = last;
                }
            }
        }

        foreach (var (source, concat) in _channelsLastViewReads)
        {
            var root = RootOf(source);
            if (_channelsLastSources.Contains(source) && _lastUse.TryGetValue(RootOf(concat), out int last) && _lastUse.TryGetValue(root, out int current)
                && last > current)
            {
                _lastUse[root] = last;
            }
        }
    }

    /// <summary>
    /// Counts the scaled conv_cl readers of each value (<see cref="_scaledConvInputs"/>), so that the value's scaled channels-last form
    /// is written once: by its producer where that is a conv_cl convolution, else staged by its first reader for the others.
    /// </summary>
    private void PlanScaledConvInputs(List<LoweringUnit> units)
    {
        PlanPlainConvInputs(units);
        if (!DiagnosticSwitches.ConvChannelsLastScaledShared)
        {
            return;
        }

        var reads = new Dictionary<Value, int>();
        foreach (var node in units.SelectMany(u => u.Nodes))
        {
            foreach (var input in node.Inputs)
            {
                reads[input] = reads.GetValueOrDefault(input) + 1;
            }

            if (node.Op.Name == "Conv" && !_convConcats.ContainsKey(node.Inputs[0]) && !node.Inputs.Skip(1).Contains(node.Inputs[0])
                && ChooseConvChannelsLast(node) is { Scaled: true })
            {
                if (!_scaledConvInputs.TryGetValue(node.Inputs[0], out var readers))
                {
                    _scaledConvInputs[node.Inputs[0]] = readers = [];
                }

                readers.Add(node);
            }
        }

        foreach (var (value, readers) in _scaledConvInputs)
        {
            if (reads[value] == readers.Count && !_segmentOutputs.Contains(value))
            {
                _scaledConvInputsOnly.Add(value);
            }
        }
    }

    /// <summary>
    /// Counts the plain conv_cl readers of each value (<see cref="_plainConvInputs"/>, reduced precision, #575), so that the value's
    /// channels-last 16-bit form is written once: by its producer where that stores one (<see cref="ScaledOutputFor"/>), else staged by
    /// its first reader for the others. Concatenations planned for conv_cl (<see cref="_channelsLastConcats"/>, <see cref="_convConcats"/>)
    /// keep their own staging.
    /// </summary>
    private void PlanPlainConvInputs(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvChannelsLastShared || !_opt.Compile.AllowReducedPrecision)
        {
            return;
        }

        var reads = new Dictionary<Value, int>();
        var mixed = new HashSet<Value>();
        foreach (var node in units.SelectMany(u => u.Nodes))
        {
            foreach (var input in node.Inputs)
            {
                reads[input] = reads.GetValueOrDefault(input) + 1;
            }

            var x = node.Inputs.Length > 0 ? node.Inputs[0] : null;
            if (node.Op.Name != "Conv" || x is null || _convConcats.ContainsKey(x) || _channelsLastConcats.ContainsKey(x) || node.Inputs.Skip(1).Contains(x)
                || ChooseConvChannelsLast(node) is not { Scaled: false } form)
            {
                continue;
            }

            if (!_plainConvInputs.TryGetValue(x, out var entry))
            {
                _plainConvInputs[x] = entry = (form.Type, []);
            }
            else if (entry.Type != form.Type)
            {
                mixed.Add(x);
            }

            entry.Readers.Add(node);
        }

        foreach (var value in mixed)
        {
            _plainConvInputs.Remove(value);
        }

        foreach (var (value, entry) in _plainConvInputs)
        {
            if (reads[value] == entry.Readers.Count && !_segmentOutputs.Contains(value))
            {
                _plainConvInputsOnly.Add(value);
            }
        }

        foreach (var (target, (slot, parts)) in _plainConcatParts)
        {
            // Each part read once by the concatenation and else by plain conv_cl readers of its type; a source only by the parts' Slices.
            bool PartOnly(Value part) => reads.GetValueOrDefault(part)
                                         == 1 + (_plainConvInputs.TryGetValue(part, out var entry) && entry.Type == slot.Type ? entry.Readers.Count : 0);
            if (parts.All(PartOnly) && !_segmentOutputs.Contains(target) && !parts.Any(_segmentOutputs.Contains)
                && (parts is [var single] && single == target || reads.GetValueOrDefault(target) == parts.Length))
            {
                _plainConcatPartsOnly.Add(target);
            }
        }
    }

    /// <summary>
    /// The scaled channels-last form a conv_cl convolution (or, #566, a conv_dw / pool launch, called with OG = O) writing
    /// <paramref name="output"/> (f32 <paramref name="y"/>, O output channels in groups of OG) also stores for the value's scaled
    /// readers (<c>YS</c>), registered in <see cref="_scaledStaged"/>;
    /// null when no scaled conv reads the value or the channels do not form whole 8-channel items per group. <c>Only</c>: the
    /// value's readers are all scaled conv_cl convolutions that take this form (their weights split), so y itself is not stored.
    /// With reduced precision the plain form instead (#575, null <c>Exponents</c>, <c>YS_PLAIN</c>): the channels-last 16-bit
    /// input of the value's plain conv_cl readers (<see cref="_plainConvInputs"/>), registered in <see cref="_plainStaged"/>.
    /// </summary>
    private (TensorRef X, TensorRef? Exponents, bool Only)? ScaledOutputFor(Value output, TensorRef y, long O, long OG)
    {
        if (y.Type != DataType.F32 || y.Rank != 4 || O % 8 != 0 || OG % 8 != 0 || output.Shape.Dims.Skip(1).Any(d => d.IsSymbolic))
        {
            return null;
        }

        if (_plainConcatParts.TryGetValue(output, out var target))
        {
            // Its channel range of a channels-last concatenation that only plain conv_cl convolutions read (#575).
            var (slot, parts) = target;
            if (parts.Any(_plainConcatWritten.Contains))
            {
                return null;
            }

            var whole = ChannelsLastTarget(slot);
            var range = whole with { ByteOffset = whole.ByteOffset + slot.Channel * whole.Type.ElementSize, Shape = (long[])y.Shape.Clone(), Symbol = y.Symbol };
            long channel = slot.Channel;
            foreach (var part in parts)
            {
                _plainConcatWritten.Add(part);
                if (_plainConvInputs.TryGetValue(part, out var partReaders) && partReaders.Type == slot.Type)
                {
                    // Its plain conv_cl readers read its range (strided by the concatenation's channels; kept alive, ExtendChannelsLastSources).
                    _plainStaged[part] = whole with
                    {
                        ByteOffset = whole.ByteOffset + channel * whole.Type.ElementSize, Shape = [y.Shape[0], .. BoundShape(part.Shape)[1..]], Symbol = y.Symbol,
                    };
                }

                channel += part.Shape[1].Fixed;
            }

            return (range, null, DiagnosticSwitches.ConvChannelsLastSkipF32 && _plainConcatPartsOnly.Contains(output) && RootOf(output) == output);
        }

        if (_plainConvInputs.TryGetValue(output, out var plain))
        {
            if (!DiagnosticSwitches.ConvChannelsLastProducers || _plainStaged.ContainsKey(output))
            {
                return null;
            }

            var cl = ChannelsLastScratch(output.Shape, plain.Type, output) with { Shape = (long[])y.Shape.Clone(), Symbol = y.Symbol };
            _plainStaged[output] = cl;
            return (cl, null, DiagnosticSwitches.ConvChannelsLastSkipF32 && _plainConvInputsOnly.Contains(output) && RootOf(output) == output);
        }

        if (!DiagnosticSwitches.ConvChannelsLastScaledProducers)
        {
            return null;
        }

        // A part of a concatenation read by scaled conv_cl convolutions: its channel range of the concatenation's scaled form (#567).
        if (ScaledConcatOutputFor(output, y) is { } concatOut)
        {
            return concatOut;
        }

        if (!_scaledConvInputs.TryGetValue(output, out var readers) || _scaledStaged.ContainsKey(output))
        {
            return null;
        }

        // A reader whose weights cannot be split leaves conv_cl and reads y (LowerConvChannelsLast); SplitWeights is cached.
        bool only = DiagnosticSwitches.ConvChannelsLastScaledSkipF32 && _scaledConvInputsOnly.Contains(output) && RootOf(output) == output
                    && readers.All(r => SplitWeights(r.Inputs[1], Ref(r.Inputs[1]), r.Inputs[1].Shape[2].Fixed * r.Inputs[1].Shape[3].Fixed) is not null);
        var (x, exponents) = StageScaledShared(output, y.Shape, y.Symbol);
        return (x, exponents, only);
    }

    /// <summary>
    /// The layout macros of a scaled output (<paramref name="x"/>, <paramref name="exponents"/>) of <paramref name="channels"/> channels
    /// that is a channel range of a concatenation's scaled form (#567): items per pixel <c>YS_PS</c>, exponent bytes per batch item
    /// <c>YS_EN</c>; none for a whole tensor (the kernels' defaults).
    /// </summary>
    private static (string, object)[] ScaledOutputLayout(TensorRef x, TensorRef exponents, long channels)
        => x.Strides[3] == channels ? [] : [("YS_PS", x.Strides[3] / 8), ("YS_EN", exponents.Strides[0])];

    /// <summary>
    /// The macros of a kernel storing <paramref name="output"/> (<see cref="ScaledOutputFor"/>) beside or instead of y: <c>YS</c>,
    /// <c>YS_ONLY</c> and the scaled form's layout, or the plain form's <c>YS_PLAIN</c> / <c>YS_BF16</c>.
    /// </summary>
    private static (string, object)[] ChannelsLastOutputMacros((TensorRef X, TensorRef? Exponents, bool Only) output, long channels)
        => [("YS", true), ("YS_ONLY", output.Only),
            .. output.Exponents is { } e ? ScaledOutputLayout(output.X, e, channels)
                : [("YS_PLAIN", true), ("YS_BF16", output.X.Type == DataType.BF16), .. output.X.Strides[3] == channels ? [] : new (string, object)[] { ("YS_PS", output.X.Strides[3] / 8) }]];

    /// <summary>The tensors such a kernel writes besides y, in parameter order: the items and, for the scaled form, the exponent bytes.</summary>
    private static TensorRef[] ChannelsLastOutputTensors(TensorRef x, TensorRef? exponents) => exponents is { } e ? [x, e] : [x];

    /// <summary>The label suffix of a kernel storing such an output.</summary>
    private static string ChannelsLastOutputLabel((TensorRef X, TensorRef? Exponents, bool Only)? output)
        => output is not { } o ? "" : o.Only ? $" {(o.Exponents is null ? "cl" : "scaled")} out only" : $" +{(o.Exponents is null ? "cl" : "scaled")} out";

    /// <summary>
    /// The tensors of <paramref name="value"/>'s shared scaled channels-last form (<see cref="_scaledStaged"/>; items of
    /// <paramref name="shape"/> and their exponent bytes), released with the value.
    /// </summary>
    private (TensorRef X, TensorRef Exponents) StageScaledShared(Value value, long[] shape, string? symbol)
    {
        var x = ChannelsLastScratch(value.Shape, DataType.F16, value) with { Shape = shape, Symbol = symbol };
        var exponents = RootScratch(DataType.U8, [shape[0], shape[1] * shape[2] * shape[3] / 8], symbol, value);
        _scaledStaged[value] = (x, exponents);
        return (x, exponents);
    }

    /// <summary>
    /// Registers <paramref name="part"/> as staged by its producer at <paramref name="slot"/> when the producer qualifies (see
    /// <see cref="PlanChannelsLastConcats"/>); false otherwise.
    /// </summary>
    private bool PlanChannelsLastPart(Value part, ChannelsLastSlot slot, Dictionary<Value, List<(Node Node, int Index)>> readers, Dictionary<Value, Node> singleNodeUnits)
    {
        if (!singleNodeUnits.TryGetValue(part, out var producer) || _segmentOutputs.Contains(part) || readers[part].Count != 1 || _channelsLastParts.ContainsKey(part)
            || producer.Inputs.Any(i => i.Rank != 4 || i.Type != DataType.F32 && i.Type != DataType.F16 && i.Type != DataType.BF16))
        {
            return false;
        }

        if (producer.Op.Name == "Cast" && part.Type == DataType.F32)
        {
            _channelsLastParts[part] = slot;
            return true;
        }

        if (producer.Op.Name == "Concat" && producer.Attributes.Get<int>("axis") is 0 or -4 && producer.Inputs.All(i => !i.Shape[0].IsSymbolic)
            && producer.Inputs.Distinct().Count() == producer.Inputs.Length)
        {
            _channelsLastParts[part] = slot;
            long batch = slot.Batch;
            foreach (var input in producer.Inputs)
            {
                PlanChannelsLastPart(input, slot with { Batch = batch }, readers, singleNodeUnits);
                batch += input.Shape[0].Fixed;
            }

            return true;
        }

        return false;
    }

    /// <summary>
    /// Lowers the single node of a unit whose output is staged in place (<see cref="_channelsLastParts"/>): the inputs of a Cast or a
    /// batch Concat staged at the output's slot. False when <paramref name="node"/> has no such slot.
    /// </summary>
    private bool TryLowerChannelsLastPart(Node node)
    {
        if (node.Outputs is not [var output] || !_channelsLastParts.TryGetValue(output, out var slot))
        {
            return false;
        }

        long batch = slot.Batch;
        foreach (var input in node.Op.Name == "Cast" ? node.Inputs.Take(1) : node.Inputs)
        {
            if (!_channelsLastParts.ContainsKey(input))
            {
                StageChannelsLast(Ref(input), ChannelsLastTarget(slot with { Batch = batch }), slot.Channel, [node], $"{node.Op.Name.ToLowerInvariant()} {output.Name} channels-last");
            }

            batch += input.Shape[0].Fixed;
        }

        return true;
    }

    /// <summary>
    /// The channels-last tensor of <paramref name="slot"/> (allocated on first use) from its batch offset on: the concatenation's
    /// output, or the part's own tensor (released with the concatenation's output).
    /// </summary>
    private TensorRef ChannelsLastTarget(ChannelsLastSlot slot)
    {
        TensorRef target;
        if (slot.Owner == slot.Concat)
        {
            target = _refs.TryGetValue(slot.Concat, out var existing) ? existing : ProduceChannelsLast(slot.Concat, slot.Type);
        }
        else if (!_channelsLastOwned.TryGetValue(slot.Owner, out target!))
        {
            target = ChannelsLastScratch(slot.Owner.Shape, slot.Type, slot.Concat);
            _channelsLastOwned[slot.Owner] = target;
        }

        return target with { ByteOffset = target.ByteOffset + slot.Batch * target.Strides[0] * target.Type.ElementSize };
    }

    /// <summary>A dense tensor in the arena, released with <paramref name="owner"/>'s root.</summary>
    private TensorRef RootScratch(DataType type, long[] shape, string? symbol, Value owner)
    {
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, Math.Max(16, type.ByteSize(shape.Aggregate(1L, (a, b) => a * b))));
        var root = RootOf(owner);
        if (!_rootScratch.TryGetValue(root, out var list))
        {
            _rootScratch[root] = list = [];
        }

        list.Add(allocation);
        return new TensorRef(_arena, offset, type, shape, TensorRef.DenseStrides(shape), symbol);
    }

    /// <summary>A channels-last tensor of <paramref name="shape"/> in the arena, released with <paramref name="owner"/>'s root.</summary>
    private TensorRef ChannelsLastScratch(Shape shape, DataType type, Value owner)
    {
        var bounds = BoundShape(shape);
        var allocation = new object();
        long offset = _alloc.Allocate(allocation, Math.Max(16, type.ByteSize(bounds.Aggregate(1L, (a, b) => a * b))));
        var root = RootOf(owner);
        if (!_rootScratch.TryGetValue(root, out var list))
        {
            _rootScratch[root] = list = [];
        }

        list.Add(allocation);
        return new TensorRef(_arena, offset, type, bounds, ChannelsLastStrides(bounds), shape.Symbol);
    }

    /// <summary>
    /// The concatenation planned by <see cref="PlanChannelsLastConcats"/>. Read in place: the parts' channels-last tensors (the
    /// copies of their sources, their own staged tensors), or, when their strides differ, one tensor they are staged into. Else
    /// each part not staged by its producer is staged into its channel range.
    /// </summary>
    private void LowerConcatChannelsLast(Node n, DataType type, bool inPlace)
    {
        if (!inPlace)
        {
            long offset = 0;
            foreach (var input in n.Inputs)
            {
                if (!_channelsLastParts.ContainsKey(input) && !_plainConcatWritten.Contains(input))
                {
                    StageChannelsLast(Ref(input), ChannelsLastTarget(new ChannelsLastSlot(n.Output, n.Output, type, offset, 0)), offset, [n], $"concat {n.Output.Name} channels-last");
                }

                offset += input.Shape[1].Fixed;
            }

            _ = ChannelsLastTarget(new ChannelsLastSlot(n.Output, n.Output, type, 0, 0));
            return;
        }

        var parts = new List<TensorRef>();
        foreach (var input in n.Inputs)
        {
            var slot = new ChannelsLastSlot(n.Output, input, type, 0, 0);
            if (_channelsLastParts.ContainsKey(input))
            {
                parts.Add(ChannelsLastTarget(slot));
            }
            else if (_channelsLastViews.TryGetValue(input, out var source) && _channelsLastSources.Contains(source)
                     && ChannelsLastView(Ref(input), source, type, n) is { } view)
            {
                parts.Add(view);
            }
            else
            {
                var own = ChannelsLastTarget(slot);
                StageChannelsLast(Ref(input), own, 0, [n], $"concat {n.Output.Name} part channels-last");
                parts.Add(own);
            }
        }

        if (parts.All(p => IsChannelsLast(p, type) && p.Strides.SequenceEqual(parts[0].Strides)))
        {
            _channelsLastInputs[n.Output] = parts;
            return;
        }

        var y = ProduceChannelsLast(n.Output, type);
        long channel = 0;
        foreach (var part in parts)
        {
            StageChannelsLast(part, y, channel, [n], $"concat {n.Output.Name} channels-last");
            channel += part.Shape[1];
        }
    }

    /// <summary>
    /// <paramref name="part"/> (a slice of <paramref name="source"/>'s dense tensor: same strides) as a view of the source's
    /// channels-last copy, staged on first use and released with the source; null when it is no such slice.
    /// </summary>
    private TensorRef? ChannelsLastView(TensorRef part, Value source, DataType type, Node concat)
    {
        var whole = Ref(source);
        if (whole.Rank != 4 || !whole.IsDense || part.Buffer != whole.Buffer || part.Type != whole.Type || !part.Strides.SequenceEqual(whole.Strides)
            || part.ByteOffset < whole.ByteOffset)
        {
            return null;
        }

        long element = (part.ByteOffset - whole.ByteOffset) / whole.Type.ElementSize;
        long n = element / whole.Strides[0];
        long c = element % whole.Strides[0] / whole.Strides[1];
        long h = element % whole.Strides[1] / whole.Strides[2];
        long w = element % whole.Strides[2];
        if (c % 8 != 0)
        {
            return null;
        }

        if (!_channelsLastCopies.TryGetValue(source, out var copy))
        {
            copy = ChannelsLastScratch(source.Shape, type, source);
            StageChannelsLast(whole, copy, 0, [concat], $"{source.Name} channels-last copy");
            _channelsLastCopies[source] = copy;
        }

        long offset = n * copy.Strides[0] + c + h * copy.Strides[2] + w * copy.Strides[3];
        return copy with { ByteOffset = copy.ByteOffset + offset * type.ElementSize, Shape = part.Shape, Symbol = part.Symbol };
    }

    /// <summary>A channels-last 16-bit (<paramref name="type"/>) tensor for <paramref name="v"/>, allocated in the arena under its value.</summary>
    private TensorRef ProduceChannelsLast(Value v, DataType type)
    {
        var shape = BoundShape(v.Shape);
        long bytes = type.ByteSize(shape.Aggregate(1L, (a, b) => a * b));
        long offset = _alloc.Allocate(v, Math.Max(bytes, 16));
        var r = new TensorRef(_arena, offset, type, shape, ChannelsLastStrides(shape), v.Shape.Symbol);
        _refs[v] = r;
        return r;
    }

    /// <summary>Element strides of the channels-last layout of [N, C, H, W]: channel stride 1.</summary>
    private static long[] ChannelsLastStrides(long[] shape) => [shape[1] * shape[2] * shape[3], 1, shape[3] * shape[1], shape[1]];

    /// <summary>True when <paramref name="x"/> is channels-last <paramref name="type"/> with 16-byte aligned 8-channel items.</summary>
    private static bool IsChannelsLast(TensorRef x, DataType type)
        => x.Type == type && x.Rank == 4 && x.Strides[1] == 1 && x.Strides[0] % 8 == 0 && x.Strides[2] % 8 == 0 && x.Strides[3] % 8 == 0
           && x.ByteOffset % 16 == 0;

    /// <summary>
    /// Emits conv_cl_stage: <paramref name="x"/> [N, C, H, W] (any strides, f32 / f16 / bf16) into channels [offset, offset + C) of
    /// <paramref name="y"/>. With <paramref name="exponents"/> (u8, one per 8-channel item of <paramref name="y"/>) the scaled form:
    /// each item scaled by its own power of two, whose exponent byte goes there.
    /// </summary>
    private void StageChannelsLast(TensorRef x, TensorRef y, long channelOffset, Node[] nodes, string name, TensorRef? exponents = null)
    {
        long c = x.Shape[1];
        long pixels = x.Shape[2] * x.Shape[3];
        long perThread = c % 16 == 0 ? 16 : 8;
        int format = WeightFormat(x.Type) ?? throw new NotSupportedException($"channels-last staging of {x.Type}");
        var macros = Macros(("C", c), ("H", x.Shape[2]), ("W", x.Shape[3]),
            ("XS_N", x.Strides[0]), ("XS_C", x.Strides[1]), ("XS_H", x.Strides[2]), ("XS_W", x.Strides[3]), ("XFMT", format),
            ("OS_N", y.Strides[0]), ("OS_H", y.Strides[2]), ("OS_W", y.Strides[3]), ("C_OFF", channelOffset), ("V", perThread),
            ("XBF16", y.Type == DataType.BF16), ("SCALED", exponents is not null));
        if (exponents is not null && y.Shape[1] != c)
        {
            // One part of a concatenation: the exponent planes' batch stride is the whole tensor's.
            macros["CT"] = y.Shape[1].ToString(CultureInfo.InvariantCulture);
        }

        var kernel = Lib("conv_cl.slang", "conv_cl_stage", macros);
        long items = pixels * (c / perThread);
        var source = x;
        y = y with { Shape = [x.Shape[0], y.Shape[1], y.Shape[2], y.Shape[3]], Symbol = x.Symbol };
        KernelArg[] exponentArgs = exponents is { } e ? [Pointer(e)] : [];
        Emit(name, nodes, [Always(kernel, b => new Grid(Grid.Div(Rows(b, source) * items, 256)))],
            [Pointer(x), Pointer(y), .. exponentArgs, CountArg(x, pixels), CountArg(x, items)], [x], exponents is { } written ? [y, written] : [y]);
    }

    /// <summary>
    /// The channels-last weights of constant conv weight <paramref name="weight"/> ([O, CG, KH, KW], f32 / f16 / bf16): [O, KH·KW·CG]
    /// of <paramref name="type"/>, each row reordered tap-major (k = tap · CG + channel), converted on the host when uploaded.
    /// </summary>
    private TensorRef ChannelsLastWeights(Value weight, DataType type)
    {
        if (_channelsLastWeights.TryGetValue((weight, type), out var cached))
        {
            return cached;
        }

        long rows = weight.Shape[0].Fixed;
        long channels = weight.Shape[1].Fixed;
        long taps = weight.Shape[2].Fixed * weight.Shape[3].Fixed;
        var sourceType = weight.Type;
        byte[] Original()
        {
            if (weight.Kind == ValueKind.Constant)
            {
                return weight.ConstantData!;
            }

            var bytes = new byte[sourceType.ByteSize(rows * channels * taps)];
            weight.Weight!.Source.Read(0, bytes);
            return bytes;
        }

        string name = $"{weight.Name}:{type.Name}:tap-major";
        WeightInfo Create() => new()
        {
            Name = name,
            Type = type,
            Shape = new Shape(rows, channels * taps),
            Source = new TransientWeightSource(type.ByteSize(rows * channels * taps), () => HalfTapMajor.Convert(Original(), sourceType, type, rows, channels, taps),
                weight.Kind == ValueKind.Weight ? weight.Weight!.Source : null),
        };

        var info = weight.Kind == ValueKind.Weight ? DerivedWeightCache.Get(weight.Weight!, (type.Name, rows, channels, taps), Create) : Create();
        var r = new TensorRef(NewBuffer(BufferKind.Weight, info.Name, info.ByteSize, w: info), 0, type, [rows, channels * taps], [channels * taps, 1], null);
        _channelsLastWeights[(weight, type)] = r;
        return r;
    }

    /// <summary>
    /// Stages convolution <paramref name="n"/>'s input into a new channels-last tensor of <paramref name="type"/> (with
    /// <paramref name="exponents"/> of the scaled form): the input itself, or each part of a concatenation read from its parts
    /// (<paramref name="concat"/>, #537) into its channel range, so the concatenation is never materialized.
    /// </summary>
    private TensorRef StageConvInputChannelsLast(Node n, DataType type, ConvConcatParts? concat, string name, bool scaled, out TensorRef? exponents)
    {
        if (concat is not null && _convConcatStaged.TryGetValue((concat.Concat.Output, type, scaled), out var staged))
        {
            exponents = staged.Exponents;
            return staged.X;
        }

        if (concat is null && scaled && _scaledStaged.TryGetValue(n.Inputs[0], out var shared))
        {
            // Written by the input's producer or by an earlier reader's stage (#542).
            exponents = shared.Exponents;
            return shared.X;
        }

        TensorRef[] sources = concat is { } c ? [.. c.Parts.Select(Ref)] : [Ref(n.Inputs[0])];
        long[] shape = [sources[0].Shape[0], sources.Sum(p => p.Shape[1]), sources[0].Shape[2], sources[0].Shape[3]];
        var symbol = sources[0].Symbol;
        long[] exponentShape = [shape[0], shape[1] * shape[2] * shape[3] / 8];
        TensorRef x;
        if (concat is null && scaled && _scaledConvInputs.GetValueOrDefault(n.Inputs[0])?.Count > 1)
        {
            // Staged once for every scaled reader of the value (resnet's downsample and first bottleneck convs).
            (x, var e) = StageScaledShared(n.Inputs[0], shape, symbol);
            exponents = e;
        }
        else if (concat is null && !scaled && _plainConvInputs.TryGetValue(n.Inputs[0], out var plainReaders) && plainReaders.Readers.Count > 1
                 && DiagnosticSwitches.ConvChannelsLastShared)
        {
            // Staged once for every plain reader of the value (#575).
            x = ChannelsLastScratch(n.Inputs[0].Shape, type, n.Inputs[0]) with { Shape = shape, Symbol = symbol };
            _plainStaged[n.Inputs[0]] = x;
            exponents = null;
        }
        else if (concat is null)
        {
            x = Temp(type, shape, symbol) with { Strides = ChannelsLastStrides(shape) };
            exponents = scaled ? Temp(DataType.U8, exponentShape, symbol) : null;
        }
        else if (scaled && (_scaledConcatTensors.ContainsKey(concat.Concat.Output) || _scaledConcatTargets.Values.Any(t => t.Concat == concat.Concat)))
        {
            // Parts' producers wrote theirs into it (#567): the others are staged into their channel ranges.
            (x, var e) = ScaledConcatTensors(concat.Concat);
            exponents = e;
            _convConcatStaged[(concat.Concat.Output, type, scaled)] = (x, exponents);
        }
        else
        {
            // Kept until the concatenation's last conv reader, which reads the same staged tensor (RAFT's convz / convr).
            x = ChannelsLastScratch(concat.Concat.Output.Shape, type, concat.Concat.Output) with { Shape = shape, Symbol = symbol };
            exponents = scaled ? RootScratch(DataType.U8, exponentShape, symbol, concat.Concat.Output) : null;
            _convConcatStaged[(concat.Concat.Output, type, scaled)] = (x, exponents);
        }

        long channel = 0;
        for (int i = 0; i < sources.Length; i++)
        {
            if (concat is null || !scaled || !_scaledConcatWritten.Contains(concat.Parts[i]))
            {
                StageChannelsLast(sources[i], x, channel, [n], concat is null ? name : $"{name} part", exponents);
            }

            channel += sources[i].Shape[1];
        }

        return x;
    }

    /// <summary>
    /// Lowers convolution <paramref name="n"/> (with <paramref name="epilogue"/>'s group in its store) through conv_cl; false (nothing
    /// emitted) when the scaled form's weights cannot be split. With <paramref name="concat"/> its input is a concatenation read
    /// from its parts (<see cref="PlanConvConcatInputs"/>), staged part by part.
    /// </summary>
    private bool LowerConvChannelsLast(Node n, Node[] nodes, ConvEpilogue? fused, ConvEpilogueCode? epilogue, ConvChannelsLastForm form, string fusedLabel,
        ConvConcatParts? concat = null)
    {
        long taps = n.Inputs[1].Shape[2].Fixed * n.Inputs[1].Shape[3].Fixed;
        var split = form.Scaled ? SplitWeights(n.Inputs[1], Ref(n.Inputs[1]), taps) : null;
        if (form.Scaled && split is null)
        {
            return false;
        }

        TensorRef x;
        TensorRef? exponents = null;
        var parts = _channelsLastInputs.GetValueOrDefault(n.Inputs[0]) ?? [];
        if (form.Scaled)
        {
            // The scaled items and their exponents, staged from the input (no other producer writes them).
            x = StageConvInputChannelsLast(n, form.Type, concat, $"conv {n.Output.Name} stage channels-last scaled", scaled: true, out exponents);
        }
        else if (parts.Count > 0)
        {
            x = parts[0];
        }
        else if (concat is null && _plainStaged.TryGetValue(n.Inputs[0], out var plainShared))
        {
            // Written by the input's producer or by an earlier reader's stage (#575).
            x = plainShared;
        }
        else if (concat is not null || !IsChannelsLast(Ref(n.Inputs[0]), form.Type))
        {
            x = StageConvInputChannelsLast(n, form.Type, concat, $"conv {n.Output.Name} stage channels-last", scaled: false, out _);
        }
        else
        {
            x = Ref(n.Inputs[0]);
        }

        var w = split is { } s ? s.Parts : ChannelsLastWeights(n.Inputs[1], form.Type);
        TensorRef? bias = n.Inputs.Length > 2 ? AsDenseF32(Ref(n.Inputs[2]), "conv-bias") : null;
        var a = n.Attributes;
        var st = a.Get("strides", new long[] { 1, 1 });
        var pd = a.Get("pads", new long[] { 0, 0, 0, 0 });
        var dl = a.Get("dilations", new long[] { 1, 1 });
        long G = a.Get("groups", 1L);
        long O = n.Inputs[1].Shape[0].Fixed;
        long CG = n.Inputs[1].Shape[1].Fixed;
        long KH = n.Inputs[1].Shape[2].Fixed;
        long KW = n.Inputs[1].Shape[3].Fixed;
        long OG = O / G;
        var y = Produce(fused?.Output ?? n.Output);
        var scaledOut = ScaledOutputFor(fused?.Output ?? n.Output, y, O, OG);
        long HW = y.Shape[2] * y.Shape[3];
        long K = CG * KH * KW;
        long bound = x.Symbol is null ? x.Shape[0] : Bound(Dim.Sym(x.Symbol));
        long channelsTotal = parts.Count > 0 ? parts.Count * x.Shape[1] : x.Shape[1];
        var macros = new List<(string, object)>
        {
            ("C", channelsTotal), ("H", x.Shape[2]), ("W", x.Shape[3]), ("O", O), ("HO", y.Shape[2]), ("WO", y.Shape[3]), ("CG", CG), ("OG", OG), ("G", G),
            ("KH", KH), ("KW", KW), ("SH", st[0]), ("SW", st[1]), ("PH", pd[0]), ("PW", pd[1]), ("DH", dl[0]), ("DW", dl[1]),
            ("XS_N", x.Strides[0]), ("XS_H", x.Strides[2]), ("XS_W", x.Strides[3]), ("NOPAD", pd.All(p => p == 0)), ("XBF16", form.Type == DataType.BF16),
            ("WARPS_M", form.WarpsM), ("WARPS_N", form.WarpsN), ("FRAG_M", 4), ("FRAG_N", form.FragN), ("CL_SINGLE", form.Buffers == 1),
            ("X_PARTS", Math.Max(1, parts.Count)), ("PART_C", x.Shape[1]), ("TBK", form.TileK), ("SCALED", form.Scaled),
        };
        if (exponents is { } planes && planes.Strides[0] != x.Shape[1] / 8 * x.Shape[2] * x.Shape[3])
        {
            // A channel range of a concatenation's scaled form (#567): its exponent planes' batch stride is the whole form's.
            macros.Add(("XE_N", planes.Strides[0]));
        }

        macros.AddRange(DiagnosticSwitches.ConvChannelsLastExtraMacros.Select(m => (m.Key, (object)m.Value)));
        string type = form.Scaled ? "scaled-f16" : form.Type.Name;
        string name = $"conv {n.Output.Name} [{channelsTotal}→{O} {KH}x{KW} s{st[0]} g{G}]{fusedLabel} {type} channels-last{(parts.Count > 0 ? $" {parts.Count} parts" : "")}"
                      + ChannelsLastOutputLabel(scaledOut);
        TensorRef[] extra = split is { } scales && exponents is { } e ? [scales.Scales, e] : [.. parts.Skip(1)];
        EmitConvMatrix(name, nodes, "conv_cl.slang", "conv_cl", macros, epilogue, x, w, [.. extra.Select(p => (KernelArg)Pointer(p))], extra, bias, y, G, OG, HW, K, bound,
            form.TileRows, form.TileColumns, form.TileK, linearTiles: true,
            smallSplitOutputs: form.Scaled && form.TileK == 64 ? ConvChannelsLastScaledSmallSplitOutputs : 0,
            scaledOut: scaledOut is { } so ? (so.X, so.Exponents) : null, scaledOnly: scaledOut is { Only: true });
        return true;
    }
}
