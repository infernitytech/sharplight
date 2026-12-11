using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// Launch batches (#476): the generated one-thread-per-element kernels (<see cref="EmitGen"/>, <see cref="EmitElementwiseKernel"/>) of the
/// units of one dependency level are held back while that level is lowered and then run as one launch, each part on a range of the
/// threads. A decode step's small kernels between two matvecs (MultiHeadAttention's rotary q / k and its present K / V copies) are
/// latency, not bandwidth: on Vulkan every launch of a level shares a barrier, on CUDA side lanes start late (benchmarks §231, §253).
/// A part joins the open batch only when it neither reads what the batch writes nor writes what the batch reads; any other launch
/// that touches the batch's memory first emits the batch, so the recorded order keeps every dependency. Within a level no memory is
/// recycled (<see cref="LowerUnits"/>), so the parts of a batch never alias each other's live values. <c>SHARPLIGHT_NO_LAUNCH_BATCH=1</c>
/// emits every part on its own.
/// </summary>
internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Most elements (threads) of a part: the batches are for latency-bound launches; larger ones keep their own launch (and the
    /// 16M-thread one-dimensional grid stays far away).
    /// </summary>
    private const long MaxBatchPartElements = 1L << 20;

    /// <summary>Most threads of a batch at the bound shapes: the 65535 workgroups along x every Vulkan device offers.</summary>
    private const long MaxBatchThreads = 65535L * 256;

    /// <summary>Argument bytes of a batch launch: the push constants every Vulkan device offers (8 per pointer, 4 per count or scalar).</summary>
    private const int MaxBatchArgumentBytes = 128;

    /// <summary>Body fragments that tie a kernel to its own workgroups or grid: such kernels are never batched.</summary>
    private static readonly string[] s_unbatchableFragments = ["dtid", "SV_", "Barrier", "groupshared", "Wave", "Subgroup", "subgroup"];

    /// <summary>A member access of the parameter block (<c>p.name</c>), with the index bracket that may follow it.</summary>
    private static readonly Regex s_paramAccess = new(@"\bp\.([A-Za-z_][A-Za-z0-9_]*)(\s*\[)?", RegexOptions.CultureInvariant);

    /// <summary>An input or output pointer name of a generated kernel.</summary>
    private static readonly Regex s_pointerName = new(@"^(in|out)(\d+)$", RegexOptions.CultureInvariant);

    /// <summary>The parts held back for the open batch, in the order they were lowered.</summary>
    private readonly List<LaunchPart> _batch = [];

    /// <summary>Byte ranges the open batch reads.</summary>
    private readonly List<BufferRange> _batchReads = [];

    /// <summary>Byte ranges the open batch writes.</summary>
    private readonly List<BufferRange> _batchWrites = [];

    /// <summary>Set while a unit is lowered whose generated kernels may join the open batch.</summary>
    private bool _batchCapturing;

    /// <summary>Set while the open batch is emitted.</summary>
    private bool _batchFlushing;

    /// <summary>
    /// Holds <paramref name="part"/> back for the open batch, emitting the batch first when the part conflicts with it or would overflow
    /// its arguments. False when the part must be emitted now (outside a capturing unit, under a launch condition or write group, large,
    /// or with code that depends on its own grid).
    /// </summary>
    private bool TryBatch(LaunchPart part)
    {
        if (!_batchCapturing || _batchFlushing || DiagnosticSwitches.NoLaunchBatch || _launchCondition is not null || _writeGroup is not null
            || _disjointGroup is not null)
        {
            return false;
        }

        long elements = ElementwiseCodegen.ElementCount(part.Shape);
        if (elements == 0 || elements > MaxBatchPartElements || s_unbatchableFragments.Any(part.Body.Contains) || !BatchableAccesses(part)
            || part.Ins.Concat(part.Outs).Any(r => r.Buffer.Weight is { } w && UsesGrid(w.Type)))
        {
            return false;
        }

        var reads = part.Reads.Select(Range).ToList();
        var writes = part.Writes.Select(Range).ToList();
        if (reads.Any(r => _batchWrites.Any(r.Overlaps)) || writes.Any(w => _batchReads.Any(w.Overlaps))
            || BatchArgumentBytes([.. _batch, part]) > MaxBatchArgumentBytes
            || _batch.Sum(b => ElementwiseCodegen.ElementCount(b.Shape)) + elements > MaxBatchThreads)
        {
            FlushBatch();
        }

        _batch.Add(part);
        _batchReads.AddRange(reads);
        _batchWrites.AddRange(writes);
        return true;
    }

    /// <summary>
    /// Emits the open batch before a launch that reads what it writes or writes what it reads or writes, so the launches after it see
    /// its results (called by <see cref="Emit"/> for every launch that is not a batch part).
    /// </summary>
    private void FlushBatchBefore(IReadOnlyList<BufferRange> reads, IReadOnlyList<BufferRange> writes)
    {
        if (_batch.Count == 0 || _batchFlushing)
        {
            return;
        }

        if (reads.Any(r => _batchWrites.Any(r.Overlaps)) || writes.Any(w => _batchReads.Any(w.Overlaps) || _batchWrites.Any(w.Overlaps)))
        {
            FlushBatch();
        }
    }

    /// <summary>Emits the open batch: one part as its own launch, several as one launch.</summary>
    private void FlushBatch()
    {
        if (_batch.Count == 0)
        {
            return;
        }

        LaunchPart[] parts = [.. _batch];
        _batch.Clear();
        _batchReads.Clear();
        _batchWrites.Clear();
        // The parts were captured without a launch condition or write group; whatever launch triggered the flush may have one.
        var condition = _launchCondition;
        var group = _writeGroup;
        var disjoint = _disjointGroup;
        _launchCondition = null;
        _writeGroup = null;
        _disjointGroup = null;
        _batchFlushing = true;
        try
        {
            if (parts.Length == 1)
            {
                parts[0].EmitAlone();
            }
            else
            {
                EmitBatch(parts);
            }
        }
        finally
        {
            _batchFlushing = false;
            _launchCondition = condition;
            _writeGroup = group;
            _disjointGroup = disjoint;
        }
    }

    /// <summary>
    /// True when every parameter access of the part's body is one of its pointers indexed with brackets (rewritten to a shared
    /// pointer plus an element offset), its element count <c>p.n</c> or one of its scalars.
    /// </summary>
    private static bool BatchableAccesses(LaunchPart part)
    {
        foreach (Match m in s_paramAccess.Matches(part.Body))
        {
            string name = m.Groups[1].Value;
            if (name == "n" || part.Scalars.Any(s => s.Name == name))
            {
                continue;
            }

            var pointer = s_pointerName.Match(name);
            if (!pointer.Success || !m.Groups[2].Success)
            {
                return false;
            }

            int index = int.Parse(pointer.Groups[2].Value, CultureInfo.InvariantCulture);
            if (index >= (pointer.Groups[1].Value == "in" ? part.Ins.Count : part.Outs.Count))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Argument bytes of one launch of <paramref name="parts"/>: shared pointers, the symbolic parts' counts and the scalars.</summary>
    private static int BatchArgumentBytes(IReadOnlyList<LaunchPart> parts)
        => 8 * BatchPointers(parts).Bases.Count + 4 * (parts.Count(p => p.Symbol is not null) + parts.Sum(p => p.Scalars.Count));

    /// <summary>
    /// The pointers a batch passes: one per buffer and pointee type at the lowest byte offset the parts address it with (each part's
    /// tensor then lies a whole number of elements after it), or one per offset where that does not hold. <c>Slots</c> gives, for
    /// every part, input and output, the pointer index and the element offset from it.
    /// </summary>
    private static (List<(TensorRef Ref, string Type)> Bases, Dictionary<(LaunchPart Part, bool Output, int Index), (int Pointer, long Elements)> Slots)
        BatchPointers(IReadOnlyList<LaunchPart> parts)
    {
        var uses = new List<(LaunchPart Part, bool Output, int Index, TensorRef Ref, string Type)>();
        foreach (var part in parts)
        {
            uses.AddRange(part.Ins.Select((r, i) => (part, false, i, r, part.InTypes[i])));
            uses.AddRange(part.Outs.Select((r, i) => (part, true, i, r, part.OutTypes[i])));
        }

        var bases = new List<(TensorRef Ref, string Type)>();
        var slots = new Dictionary<(LaunchPart Part, bool Output, int Index), (int Pointer, long Elements)>();
        foreach (var group in uses.GroupBy(u => (u.Ref.Buffer, u.Type)))
        {
            var first = group.MinBy(u => u.Ref.ByteOffset);
            long size = first.Ref.Type.ElementSize;
            bool shared = group.All(u => u.Ref.Type.ElementSize == size && (u.Ref.ByteOffset - first.Ref.ByteOffset) % size == 0
                                         && (u.Ref.ByteOffset - first.Ref.ByteOffset) / size <= int.MaxValue);
            var sets = shared ? group.GroupBy(_ => 0L) : group.GroupBy(u => u.Ref.ByteOffset);
            foreach (var byOffset in sets)
            {
                var lowest = byOffset.MinBy(u => u.Ref.ByteOffset);
                int pointer = bases.Count;
                bases.Add((lowest.Ref, lowest.Type));
                foreach (var use in byOffset)
                {
                    slots[(use.Part, use.Output, use.Index)] = (pointer, (use.Ref.ByteOffset - lowest.Ref.ByteOffset) / size);
                }
            }
        }

        return (bases, slots);
    }

    /// <summary>
    /// Emits <paramref name="parts"/> as one launch: thread ranges in part order, each running its part's body with <c>idx</c> relative
    /// to the range's start, so every part computes exactly what its own launch would have.
    /// </summary>
    private void EmitBatch(IReadOnlyList<LaunchPart> parts)
    {
        var (bases, slots) = BatchPointers(parts);
        var sb = new StringBuilder();
        sb.AppendLine("#include \"math_ext.slang\"");
        sb.AppendLine("struct Params {");
        for (int j = 0; j < bases.Count; j++)
        {
            sb.AppendLine($"  {bases[j].Type}* b{j};");
        }

        var args = new List<KernelArg>(bases.Select(b => (KernelArg)Pointer(b.Ref)));
        var counts = new string[parts.Count];
        var inners = new long[parts.Count];
        for (int k = 0; k < parts.Count; k++)
        {
            var shape = parts[k].Shape;
            inners[k] = shape.Length == 0 ? 1 : ElementwiseCodegen.Pitches(shape)[0];
            if (parts[k].Symbol is { } symbol)
            {
                sb.AppendLine($"  uint c{k};");
                args.Add(new SymbolArg(symbol, inners[k]));
                counts[k] = $"p.c{k}";
            }
            else
            {
                counts[k] = $"{ElementwiseCodegen.ElementCount(shape)}u";
            }
        }

        var scalarNames = new Dictionary<(int Part, string Name), string>();
        for (int k = 0; k < parts.Count; k++)
        {
            foreach (var (name, value) in parts[k].Scalars)
            {
                string field = "s" + scalarNames.Count;
                scalarNames[(k, name)] = field;
                sb.AppendLine($"  uint {field};");
                args.Add(value);
            }
        }

        sb.AppendLine("};");
        sb.AppendLine("[shader(\"compute\")] [numthreads(256, 1, 1)]");
        sb.AppendLine("void main(uint3 dtid : SV_DispatchThreadID, uniform Params p) {");
        sb.AppendLine("  uint gidx = dtid.x;");
        for (int k = 0; k < parts.Count; k++)
        {
            var part = parts[k];
            sb.AppendLine($"  uint e{k} = {(k == 0 ? counts[k] : $"e{k - 1} + {counts[k]}")};");
            sb.AppendLine($"  if (gidx < e{k}) {{");
            sb.AppendLine(k == 0 ? "    uint idx = gidx;" : $"    uint idx = gidx - e{k - 1};");
            if (part.Shape.Length > 0)
            {
                ElementwiseCodegen.AppendCoordinates(sb, "    ", part.Shape, ElementwiseCodegen.Pitches(part.Shape));
            }

            int partIndex = k;
            string body = s_paramAccess.Replace(part.Body, m =>
            {
                string name = m.Groups[1].Value;
                if (scalarNames.TryGetValue((partIndex, name), out var field))
                {
                    return "p." + field + m.Groups[2].Value;
                }

                var pointer = s_pointerName.Match(name);
                if (!pointer.Success)
                {
                    return counts[partIndex] + m.Groups[2].Value;   // p.n (BatchableAccesses admits nothing else)
                }

                var (index, elements) = slots[(part, pointer.Groups[1].Value == "out", int.Parse(pointer.Groups[2].Value, CultureInfo.InvariantCulture))];
                return elements == 0 ? $"p.b{index}[" : $"p.b{index}[{elements}u + ";
            });
            sb.AppendLine(body);
            sb.AppendLine("    return;");
            sb.AppendLine("  }");
        }

        sb.AppendLine("}");
        var kernel = _compiler.Compile("gen.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        long Threads(Bindings b)
        {
            long total = 0;
            for (int k = 0; k < parts.Count; k++)
            {
                total += parts[k].Symbol is { } symbol ? b[symbol] * inners[k] : ElementwiseCodegen.ElementCount(parts[k].Shape);
            }

            return total;
        }

        Emit($"batch[{string.Join(" | ", parts.Select(x => x.Name))}]", parts.SelectMany(x => x.Nodes),
            [Always(kernel, b => new Grid(Grid.Div(Threads(b), 256)))], args, parts.SelectMany(x => x.Reads), parts.SelectMany(x => x.Writes));
    }
}
