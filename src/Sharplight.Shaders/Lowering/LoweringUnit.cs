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

    /// <summary>All graph nodes this unit implements, in execution order.</summary>
    public IEnumerable<Node> Nodes
    {
        get
        {
            if (Fused is null)
            {
                return BiasAdd is null ? [.. Absorbed ?? [], Node!] : [.. Gathers ?? [], .. Absorbed ?? [], Node!, BiasAdd];
            }

            Node[] dual = Dual is { } pair ? [pair.A, pair.B] : ConvHead is not null ? [ConvHead] : MatMulHead is not null ? [MatMulHead] : [];
            Node[] head = NormHead is null ? PoolHead is null ? [] : [PoolHead] : [NormHead];
            Node[] tail = NormTail is null ? [] : [NormTail];
            if (ExpertSum is { } sum)
            {
                return [.. Gathers ?? [], sum.Product, .. Fused, sum.Permute, sum.Reduce];
            }

            Node[] pooled = PoolTail is null ? [] : [.. PoolTail.Nodes];
            return [.. Gathers ?? [], .. dual, .. head, .. Fused, .. tail, .. pooled];
        }
    }
}
