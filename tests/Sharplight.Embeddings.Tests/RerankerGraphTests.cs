using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Embeddings.Tests;

/// <summary>The reranker's classify graph edits: f16 products in its attention (#2059), prefix spans (#2074); nothing else changed.</summary>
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

    [Fact]
    public void SharedPrefixSpansWidensTheRowSpansOfCausalAttention()
    {
        var graph = Graph(causal: true, window: 0);
        var edited = TextRerankerClient.SharedPrefixSpans(graph);

        Assert.NotSame(graph, edited);
        var spans = edited.Input(InputRole.RowSpans);
        Assert.Equal(new Shape([Dim.Sym("T"), Dim.Of(PrefixSpans.Columns)]), spans.Shape);
        Assert.Equal("spans", spans.Name);
        Assert.All(edited.Nodes.Where(n => n.Op == StandardOps.Attention), n => Assert.Same(spans, n.Inputs[3]));
        Assert.True(edited.Nodes.Where(n => n.Op == StandardOps.Attention).All(PrefixSpans.Has));
        Assert.Equal(graph.Nodes.Select(n => n.Op.Name), edited.Nodes.Select(n => n.Op.Name));
        Assert.Equal(new Shape([Dim.Sym("T"), Dim.Of(2)]), graph.Input(InputRole.RowSpans).Shape);
        Assert.Same(edited, TextRerankerClient.SharedPrefixSpans(edited));

        // Bidirectional attention or a window keeps the [T, 2] spans.
        var bidirectional = Graph(causal: false, window: 0);
        Assert.Same(bidirectional, TextRerankerClient.SharedPrefixSpans(bidirectional));
        var windowed = Graph(causal: true, window: 8);
        Assert.Same(windowed, TextRerankerClient.SharedPrefixSpans(windowed));
    }

    private static ComputeGraph Graph(bool causal, int window)
    {
        var t = Dim.Sym("T");
        var b = new GraphBuilder("classify", _ => null);
        var q = b.Input("q", InputRole.Other, DataType.F32, new Shape([t, 4, 16]));
        var k = b.Input("k", InputRole.Other, DataType.F32, new Shape([t, 2, 16]));
        var v = b.Input("v", InputRole.Other, DataType.F32, new Shape([t, 2, 16]));
        var spans = b.Input("spans", InputRole.RowSpans, DataType.I32, new Shape([t, 2]));
        var attrs = window > 0
            ? Attributes.From(("scale", 0.25f), ("causal", causal), ("window", window))
            : Attributes.From(("scale", 0.25f), ("causal", causal));
        var o = b.Emit1("Attention", [q, k, v, spans], attrs);
        var o2 = b.Emit1("Attention", [b.Emit1("Relu", [o], Attributes.Empty), k, v, spans], attrs);
        b.Output("o", o2);
        return b.Build();
    }
}
