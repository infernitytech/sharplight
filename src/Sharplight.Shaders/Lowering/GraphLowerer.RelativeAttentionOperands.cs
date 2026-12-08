using System.Globalization;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// The f16 operands of the tensor-operation RelativeAttention written by their producers (#1837).
internal sealed partial class GraphLowerer
{
    /// <summary>The operands of tensor-operation RelativeAttention nodes that their producers write, by the produced value (<see cref="RelativeAttentionOperandOf"/>).</summary>
    private readonly Dictionary<Value, RelativeAttentionOperand> _relativeOperands = [];

    /// <summary>The same operands by (attention node, input).</summary>
    private readonly Dictionary<(Node Node, int Input), RelativeAttentionOperand> _relativeOperandInputs = [];

    /// <summary>The values whose only reader is one operand of a tensor-operation RelativeAttention (through reshapes), computed on first use.</summary>
    private Dictionary<Value, (Node Node, int Input)>? _relativeOperandCandidates;

    /// <summary>
    /// The values a tensor-operation RelativeAttention (<see cref="RelativeAttentionTensorOps"/>) reads as qc, qp, k, v or positions whose
    /// only reader is that input, directly or through reshapes with no other reader: the values whose producers may write the operand's f16
    /// rows (<see cref="RelativeAttentionOperandOf"/>). A value read as two operands is none.
    /// </summary>
    private Dictionary<Value, (Node Node, int Input)> RelativeOperandCandidates()
    {
        if (_relativeOperandCandidates is not null)
        {
            return _relativeOperandCandidates;
        }

        var candidates = new Dictionary<Value, (Node Node, int Input)>();
        var duplicates = new HashSet<Value>();
        if (!DiagnosticSwitches.RelativeAttentionOperandStores || _opt.Target != ShaderTarget.Metal)
        {
            return _relativeOperandCandidates = candidates;
        }

        Dictionary<Value, List<Node>>? consumers = null;
        foreach (var n in _seg.Nodes)
        {
            if (n.Op.Name != "RelativeAttention" || n.Inputs.Length < 5 || n.Inputs[0].Shape.Rank != 3 || n.Inputs[3].Shape.Rank != 3
                || n.Inputs[0].Shape[2].IsSymbolic || n.Inputs[3].Shape[2].IsSymbolic
                || !RelativeAttentionTensorOps(n, n.Inputs[0].Shape[2].Fixed, n.Inputs[3].Shape[2].Fixed))
            {
                continue;
            }

            consumers ??= ConsumersByValue();
            for (int i = 0; i < 5; i++)
            {
                var v = n.Inputs[i];
                while (consumers.TryGetValue(v, out var readers) && readers.Count == 1 && v.Producer is { Op.Name: "Reshape" } reshape)
                {
                    v = reshape.Inputs[0];
                }

                if (v.Kind != ValueKind.Intermediate || v.Type != DataType.F32 || _segmentOutputs.Contains(v)
                    || !consumers.TryGetValue(v, out var users) || users.Count != 1 || (users[0] != n && users[0].Op.Name != "Reshape"))
                {
                    continue;
                }

                if (!candidates.TryAdd(v, (n, i)))
                {
                    duplicates.Add(v);
                }
            }
        }

        foreach (var v in duplicates)
        {
            candidates.Remove(v);
        }

        return _relativeOperandCandidates = candidates;
    }

    /// <summary>
    /// The f16 operand rows of a tensor-operation RelativeAttention that the producer of <paramref name="value"/> may write (#1837): planned
    /// (allocated, and released with the value) on the first call for a value whose only reader is one operand of such an attention
    /// (<see cref="RelativeOperandCandidates"/>) and whose dense rows are the operand's rows; null otherwise.
    /// <c>SHARPLIGHT_RELATTN_OPERAND_STORES=0</c> keeps the attention's own conversion launch.
    /// </summary>
    private RelativeAttentionOperand? RelativeAttentionOperandOf(Value value)
    {
        if (_relativeOperands.TryGetValue(value, out var planned))
        {
            return planned;
        }

        if (!RelativeOperandCandidates().TryGetValue(value, out var use) || RootOf(value) != value)
        {
            return null;
        }

        var input = use.Node.Inputs[use.Input];
        long[] shape = BoundShape(input.Shape);
        long rowElements = shape[1] * shape[2];
        long[] own = BoundShape(value.Shape);
        if (own.Length < 1 || own[0] != shape[0] || own.Aggregate(1L, (a, d) => a * d) != shape[0] * rowElements
            || value.Shape.Symbol != input.Shape.Symbol || value.Shape.Dims.Skip(1).Any(d => d.IsSymbolic))
        {
            return null;
        }

        var allocation = new object();
        if (!_rootScratch.TryGetValue(value, out var list))
        {
            _rootScratch[value] = list = [];
        }

        list.Add(allocation);
        var operand = NewRelativeOperand(use.Node, use.Input, shape[0], rowElements, allocation, scratch: false);
        _relativeOperands[value] = operand;
        _relativeOperandInputs[(use.Node, use.Input)] = operand;
        return operand;
    }

    /// <summary>
    /// A new f16 operand region for input <paramref name="input"/> of <paramref name="attention"/> with room for <paramref name="maxRows"/>
    /// rows of <paramref name="rowElements"/> values, allocated under <paramref name="key"/> (its owner releases it; <paramref name="scratch"/>:
    /// a scratch tensor of the node being lowered).
    /// </summary>
    private RelativeAttentionOperand NewRelativeOperand(Node attention, int input, long maxRows, long rowElements, object key, bool scratch)
    {
        long lead = input == 4 ? RelativeTmPosLead : 0;
        long rows = lead + maxRows + RelativeTmPad;
        long offset = _alloc.Allocate(key, rows * rowElements * 2, scratch);
        long[] regionShape = [rows, rowElements];
        return new RelativeAttentionOperand
        {
            Attention = attention,
            Input = input,
            Region = new TensorRef(_arena, offset, DataType.F16, regionShape, TensorRef.DenseStrides(regionShape), null),
            Lead = lead,
            RowElements = rowElements,
        };
    }

    /// <summary>
    /// For a fused elementwise group writing <paramref name="outputs"/> with its plain kernel: the f16 rows of the outputs that a tensor-operation
    /// RelativeAttention reads as operands (<see cref="RelativeAttentionOperandOf"/>), which the group then stores instead of their f32 rows
    /// (#1837). Without a launch condition and before anything produced the output (qc = q + bias_u, qp = q + bias_v of a conformer) the rows
    /// become the output itself, written at every step (<see cref="RelativeAttentionOperand.Always"/>); under a launch condition (a matmul's
    /// bias applied apart from the GEMMs at the steps their stores do not apply it) the group writes them at its steps
    /// (<see cref="RelativeAttentionOperand.Served"/>) and the f32 rows there are not written. Null when no output is such an operand.
    /// </summary>
    private Dictionary<Value, TensorRef>? PlaceRelativeAttentionOperands(List<Value> outputs)
    {
        Dictionary<Value, TensorRef>? rows = null;
        foreach (var o in outputs)
        {
            if (o.Type != DataType.F32 || RelativeAttentionOperandOf(o) is not { } operand || operand.Always)
            {
                continue;
            }

            var view = operand.Rows(BoundShape(o.Shape), o.Shape.Symbol);
            if (_launchCondition is { } condition)
            {
                operand.Served.Add(condition);
            }
            else if (!_refs.ContainsKey(o) && operand.Served.Count == 0)
            {
                operand.Always = true;
                _refs[o] = view;
            }
            else
            {
                continue;
            }

            (rows ??= [])[o] = view;
        }

        return rows;
    }

    /// <summary>
    /// The f16 operand rows of a tensor-operation RelativeAttention that the split-K reduction of <paramref name="p"/> writes (<c>Y_HALF</c> 2:
    /// no f32 rows, #1837) when its output <paramref name="value"/> (dense rows <paramref name="y"/> of N values) is such an operand
    /// (<see cref="RelativeAttentionOperandOf"/>; k, v and the positions of a conformer). The returned copy carries the rows for the reduction's
    /// <c>Y_HALF</c> store.
    /// </summary>
    private (RelativeAttentionOperand Operand, KvHalfCopy Copy)? SplitReduceRelativeOperand(MatMulPlan p, Value value, TensorRef y)
    {
        if (p.Macros.ContainsKey("MULTI") || p.Macros.GetValueOrDefault("Y_STRIDE", p.N.ToString(CultureInfo.InvariantCulture)) != p.N.ToString(CultureInfo.InvariantCulture)
            || !y.IsDense || y.Type != DataType.F32 || y.Shape.Length == 0 || y.MaxElements % p.N != 0 || _refs.TryGetValue(value, out var produced) && produced != y)
        {
            return null;
        }

        if (RelativeAttentionOperandOf(value) is not { } operand || operand.Always || operand.RowElements != p.N)
        {
            return null;
        }

        long[] shape = [y.MaxElements / p.N, p.N];
        var copy = new KvHalfCopy
        {
            Y = y,
            Copy = operand.Rows(shape, y.Symbol),
            Columns = p.N,
            Column0 = 0,
            KvColumn0 = 0,
            Expected = [],
            ExpectedQueries = [],
        };
        // No attention reader expects the copy: half-only (Y_HALF 2) from the start, the attention converting the f32 rows where it is not written.
        copy.Settle();
        return (operand, copy);
    }

    /// <summary>
    /// The f16 operand <paramref name="input"/> of tensor-operation RelativeAttention <paramref name="n"/>: the rows its producer wrote
    /// (<see cref="RelativeAttentionOperandOf"/>) with a conversion of the f32 rows <paramref name="f32"/> at the steps it did not, or a
    /// region of its own converted at every step.
    /// </summary>
    private RelativeAttentionOperand RelativeAttentionOperandRows(Node n, int input, TensorRef? f32)
    {
        long[] shape = BoundShape(n.Inputs[input].Shape);
        if (!_relativeOperandInputs.TryGetValue((n, input), out var operand))
        {
            object key = new();
            _temps.Add(key);
            operand = NewRelativeOperand(n, input, shape[0], shape[1] * shape[2], key, scratch: true);
        }

        if (operand.Always)
        {
            return operand;
        }

        var src = f32 ?? throw new InvalidOperationException($"relattn {n.Output.Name}: input {input} has neither f16 rows nor f32 rows.");
        var dst = operand.Rows(shape, n.Inputs[input].Shape.Symbol);
        var outer = _launchCondition;
        _launchCondition = b => (outer?.Invoke(b) ?? true) && !operand.ServedAt(b);
        EmitGen($"relattn-tm f16 {n.Output.Name} in{input.ToString(CultureInfo.InvariantCulture)}", [n], dst.Shape, dst.Symbol, [src], [dst],
            $"  p.out0[idx] = {FromFloat(DataType.F16, $"p.in0[{BroadcastLin(src, dst.Shape)}]")};");
        _launchCondition = outer;
        return operand;
    }
}
