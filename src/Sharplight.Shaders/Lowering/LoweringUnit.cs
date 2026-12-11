using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// One scheduling unit of <see cref="GraphLowerer"/>: a single node, or a fused elementwise group together with the
/// nodes that are computed inside its kernel. Units keep graph order until the scheduler reorders them by level.
/// </summary>
internal sealed class LoweringUnit
{
    /// <summary>The node of a single-node unit; null for fused groups.</summary>
    public Node? Node;

    /// <summary>The elementwise nodes of a fused group; null for single-node units.</summary>
    public List<Node>? Fused;

    /// <summary>Values of a fused group that are consumed outside the group or are segment outputs.</summary>
    public List<Value>? FusedOutputs;

    /// <summary>Row normalization (RmsNorm/L2Norm) of a group output, computed in the same kernel.</summary>
    public Node? NormTail;

    /// <summary>Row normalization whose output feeds this group, computed in the same kernel (e.g. gated RmsNorm).</summary>
    public Node? NormHead;

    /// <summary>Two matmuls (sharing x) whose outputs only feed this group: lowered as one dual matvec for small batches.</summary>
    public (Node A, Node B)? Dual;

    /// <summary>
    /// On an expert product unit (MatMulId, possibly with its <see cref="BiasAdd"/>): the elementwise group that reads only the two
    /// halves of its output along the last axis (a fused gate / up projection, gate rows first, sliced into gate and up), with the
    /// two Slice nodes (lower half first). The grouped GEMMs then compute both halves as a dual pair and store the group.
    /// </summary>
    public (LoweringUnit Group, Node Low, Node High)? Halves;

    /// <summary>A convolution whose output only feeds this group: one launch computes it with the group as its store epilogue.</summary>
    public Node? ConvHead;

    /// <summary>
    /// With <see cref="ConvHead"/> an int8 convolution: the group's second materialized value, the codes only int8 convolutions read
    /// besides the group (a residual block's quantized output, whose dequantized value the group also stores), written only in their int8
    /// channels-last form by the convolution's store (#1722).
    /// </summary>
    public Value? ConvCodes;

    /// <summary>
    /// A max pool whose output only this group reads, where the group stores the int8 channels-last codes of int8 convolutions
    /// (#1735: ResNet's QDQ after the stem's max pool): the group's kernel takes each element's window maximum itself, so the pool's
    /// f32 output is never stored (<see cref="GraphLowerer"/> PlanPoolHeads).
    /// </summary>
    public Node? PoolHead;

    /// <summary>
    /// On a unit with an int8 <see cref="ConvHead"/>: the unit of the folded max pool (<see cref="PoolHead"/>) over this unit's codes and
    /// its group, computed in the convolution's store (#1904, <c>CI8_POOL</c>), so the codes never reach memory and that unit has no launch
    /// (<see cref="GraphLowerer"/> PlanConvPools).
    /// </summary>
    public LoweringUnit? PoolTail;

    /// <summary>
    /// A weight matmul whose output only feeds this group: the split-f16 GEMM applies the group in its store (bias, activation,
    /// per-column scale, residual), other kernels run the matmul and the group as separate launches.
    /// </summary>
    public Node? MatMulHead;

    /// <summary>
    /// On a unit with a <see cref="MatMulHead"/> (#1710): the Slice nodes splitting the group's output along its last axis into two or
    /// three column ranges, each read only by one plain elementwise group (the member units, which stay in place): a QDQ encoder's merged
    /// q / k / v projection. The int8 MMA GEMM then stores every member group's output itself; the members run for the other batches.
    /// </summary>
    public List<(Node Slice, LoweringUnit Group)>? SlicedEpilogues;

    /// <summary>The unit whose <see cref="SlicedEpilogues"/> lists this member group (#1710).</summary>
    public LoweringUnit? SliceHead;

    /// <summary>
    /// On a unit with a <see cref="MatMulHead"/> (#2819): the stream mix of gated hyper-connections reading the group's output in column
    /// slices (<see cref="StreamMixPlan"/>), which the hand-written f16 GEMM's store computes for the row counts it serves.
    /// </summary>
    public StreamMixPlan? StreamMix;

    /// <summary>
    /// An Add of a constant row vector (a bias) that is the only consumer of this single-node unit's MatMul: single activation
    /// rows add it in the matvec's store instead of a separate elementwise launch.
    /// </summary>
    public Node? BiasAdd;

    /// <summary>
    /// GatherAxis nodes (rows of a table selected by indices, e.g. the per-expert biases of the selected experts) whose
    /// rows this fused group reads in place instead of from a materialized gather.
    /// </summary>
    public List<Node>? Gathers;

    /// <summary>
    /// An expert product (MatMulId) feeding this group, and the Permute and ReduceSum that sum the group's output over the
    /// expert slots of each token: decode-sized batches compute the products, the group and the slot sum in one launch.
    /// </summary>
    public (Node Product, Node Permute, Node Reduce)? ExpertSum;

    /// <summary>Nodes computed inside this unit's kernel (e.g. L2Norm of delta-rule q/k).</summary>
    public List<Node>? Absorbed;

    /// <summary>Dependency level (ASAP): launches of one level are mutually independent.</summary>
    public int Level;

    /// <summary>True when the unit only re-interprets memory (no launch).</summary>
    public bool IsView => Node is { Op.Category: OpCategory.View };

    /// <summary>All graph nodes this unit implements, in execution order (a new collection on every read).</summary>
    /// <remarks>
    /// Filled into one list instead of spreading temporary arrays (#1952: the lowerer reads it in every pass over the units, which made this
    /// getter the largest single cost of lowering a graph of thousands of units).
    /// </remarks>
    public IEnumerable<Node> Nodes
    {
        get
        {
            if (Fused is null)
            {
                if (BiasAdd is null && Absorbed is null or { Count: 0 })
                {
                    return [Node!];
                }

                var plain = new List<Node>((Gathers?.Count ?? 0) + (Absorbed?.Count ?? 0) + 2);
                if (BiasAdd is not null && Gathers is not null)
                {
                    plain.AddRange(Gathers);
                }

                if (Absorbed is not null)
                {
                    plain.AddRange(Absorbed);
                }

                plain.Add(Node!);
                if (BiasAdd is not null)
                {
                    plain.Add(BiasAdd);
                }

                return plain;
            }

            var nodes = new List<Node>((Gathers?.Count ?? 0) + Fused.Count + 4 + (PoolTail is null ? 0 : 4));
            if (Gathers is not null)
            {
                nodes.AddRange(Gathers);
            }

            if (ExpertSum is { } sum)
            {
                nodes.Add(sum.Product);
                nodes.AddRange(Fused);
                nodes.Add(sum.Permute);
                nodes.Add(sum.Reduce);
                return nodes;
            }

            if (Dual is { } pair)
            {
                nodes.Add(pair.A);
                nodes.Add(pair.B);
            }
            else if (ConvHead is not null)
            {
                nodes.Add(ConvHead);
            }
            else if (MatMulHead is not null)
            {
                nodes.Add(MatMulHead);
            }

            if (NormHead is not null)
            {
                nodes.Add(NormHead);
            }
            else if (PoolHead is not null)
            {
                nodes.Add(PoolHead);
            }

            nodes.AddRange(Fused);
            if (NormTail is not null)
            {
                nodes.Add(NormTail);
            }

            if (PoolTail is not null)
            {
                nodes.AddRange(PoolTail.Nodes);
            }

            return nodes;
        }
    }
}
