using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

/// <summary>
/// Emits the nodes of a pattern's replacement right before the node it ends in (<see cref="Anchor"/>, same placement group) and finally
/// rewrites that node to read them, so the anchor keeps its output value.
/// </summary>
internal sealed class NodeEmitter(GraphRewriter rewriter, Node anchor)
{
    /// <summary>The node the replacement is inserted before.</summary>
    public Node Anchor { get; } = anchor;

    /// <summary>Inserts one single-output node.</summary>
    /// <exception cref="ArgumentException">The op's shape inference refuses the inputs.</exception>
    public Value Insert(OpSchema op, Attributes attributes, params Value[] inputs)
        => rewriter.InsertBefore(Anchor, op, attributes, inputs, Anchor.Group)[0];

    /// <summary>A permutation view of <paramref name="x"/>.</summary>
    public Value Permute(Value x, int[] perm) => Insert(StandardOps.Permute, Attributes.From(("perm", perm)), x);

    /// <summary>Reshapes <paramref name="x"/> to [<paramref name="outer"/>, ..<paramref name="inner"/>], where the outer dimension may be symbolic.</summary>
    public Value ReshapeOuter(Value x, Dim outer, params long[] inner) => Insert(StandardOps.Reshape, ReshapeAttributes(x, outer, inner), x);

    /// <summary>Rewrites <see cref="Anchor"/> as <paramref name="op"/> over <paramref name="inputs"/>; false when that does not give its output.</summary>
    public bool Finish(OpSchema op, Attributes attributes, params Value[] inputs) => rewriter.TryRewrite(Anchor, op, attributes, inputs);

    /// <summary>The attributes of a Reshape of <paramref name="x"/> to [<paramref name="outer"/>, ..<paramref name="inner"/>].</summary>
    public static Attributes ReshapeAttributes(Value x, Dim outer, params long[] inner)
    {
        if (!outer.IsSymbolic)
        {
            return Attributes.From(("shape", (long[])[outer.Fixed, .. inner]));
        }

        return x.Rank > 0 && x.Shape[0] == outer
            ? Attributes.From(("shape", (long[])[0, .. inner]))
            : Attributes.From(("shape", (long[])[0, .. inner]), ("outer_symbol", outer.Symbol!));
    }
}
