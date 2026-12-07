using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Embeddings.Tests;

/// <summary>The reranker's classify graph edit (#2059): f16 products in its attention, nothing else changed.</summary>
public sealed class RerankerGraphTests
{
    [Fact]
    public void HalfAttentionProductsMarksOnlyTheAttentionNodes()
    {
        var t = Dim.Sym("T");
        var b = new GraphBuilder("classify", _ => null);
        var q = b.Input("q", InputRole.Other, DataType.F32, new Shape([t, 4, 16]));
        var k = b.Input("k", InputRole.Other, DataType.F32, new Shape([t, 2, 16]));
        var v = b.Input("v", InputRole.Other, DataType.F32, new Shape([t, 2, 8]));
        var spans = b.Input("spans", InputRole.Other, DataType.I32, new Shape([t, 2]));
        var o = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", 0.25f), ("causal", true)));
        b.Output("o", b.Emit1("Relu", [o], Attributes.Empty));
        var graph = b.Build();

        var edited = TextRerankerClient.HalfAttentionProducts(graph);

        Assert.NotSame(graph, edited);
        Assert.False(graph.Nodes.Single(n => n.Op == StandardOps.Attention).Attributes.Get(StandardOps.F16ProductsAttribute, false));
        var attention = edited.Nodes.Single(n => n.Op == StandardOps.Attention);
        Assert.True(attention.Attributes.Get(StandardOps.F16ProductsAttribute, false));
        Assert.True(attention.Attributes.Get("causal", false));
        Assert.Equal(0.25f, attention.Attributes.Get("scale", 0f));
        Assert.Equal(graph.Nodes.Count, edited.Nodes.Count);
        Assert.Equal(graph.Nodes.Select(n => n.Op.Name), edited.Nodes.Select(n => n.Op.Name));
        Assert.Same(edited, TextRerankerClient.HalfAttentionProducts(edited));
    }
}
