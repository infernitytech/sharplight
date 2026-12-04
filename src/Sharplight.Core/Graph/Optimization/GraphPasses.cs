namespace Sharplight.Graph.Optimization;

/// <summary>
/// Names of the passes of the default graph optimization pipeline (<see cref="GraphOptimizer.Default"/>), for switching single passes
/// off (<see cref="GraphOptimizer.Without"/>, <see cref="Models.AdapterOptions.DisabledGraphPasses"/>).
/// </summary>
public static class GraphPasses
{
    /// <summary>Bypasses nodes that return their operand unchanged (no-op reshapes, permutations, slices, casts, copies).</summary>
    public const string Identities = "identities";

    /// <summary>Collapses chains of reshapes, permutations and slices.</summary>
    public const string ViewChains = "view-chains";

    /// <summary>Evaluates nodes whose operands are all constants.</summary>
    public const string ConstantFolding = "constant-folding";

    /// <summary>Folds a constant scale of a <c>BatchMatMul</c>'s result into the product's alpha (attention scores · 1/√d).</summary>
    public const string ScaleFolding = "scale-folding";

    /// <summary>Replaces GELU written out with elementary ops (erf or tanh form) by one <c>Gelu</c> / <c>GeluTanh</c> node.</summary>
    public const string GeluFusion = "gelu-fusion";

    /// <summary>Replaces layer normalization written out with elementary ops by one <c>LayerNorm</c> node.</summary>
    public const string LayerNormFusion = "layernorm-fusion";

    /// <summary>Replaces <c>Softmax(Q·Kᵀ [+ mask]) · V</c> written out with elementary ops by one fused <c>Attention</c> node.</summary>
    public const string AttentionFusion = "attention-fusion";

    /// <summary>Merges products of one activation by several weights (Q / K / V projections, with their biases) into one product.</summary>
    public const string ProjectionMerge = "projection-merge";

    /// <summary>Merges equal nodes over equal operands.</summary>
    public const string CommonSubexpressions = "common-subexpressions";

    /// <summary>Removes nodes whose results are not used.</summary>
    public const string DeadNodes = "dead-nodes";

    /// <summary>Every pass name of the default pipeline, in pipeline order.</summary>
    public static IReadOnlyList<string> All { get; } =
        [Identities, ViewChains, ConstantFolding, ScaleFolding, GeluFusion, LayerNormFusion, AttentionFusion, ProjectionMerge, CommonSubexpressions, DeadNodes];
}
