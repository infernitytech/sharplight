using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>
/// <see cref="MaskedEmbeddingRows.AreGated"/> (#1336): the serving decoder uploads only the embedding rows up to a step's last media row when
/// the graph reads the embeddings input through <see cref="MediaRows"/>' selects, and the whole input for the older multiply form.
/// </summary>
public sealed class MaskedEmbeddingRowsTests
{
    private const int Width = 8;

    [Fact]
    public void SelectFormWithDeepstackBlocksIsGated()
    {
        var (b, tok, emb, mask) = Inputs(2 * Width);
        var media = b.Scale(b.RmsNorm(b.Slice(emb, 1, 0, Width), null, 1e-6f), 2f);
        var x = MediaRows.Replace(b, tok, media, mask);
        var deepstack = MediaRows.Gate(b, b.Slice(emb, 1, Width, Width), mask);
        b.Output("y", b.Add(b.Silu(x), deepstack));
        var g = b.Build();

        Assert.True(MaskedEmbeddingRows.AreGated(g, g.Input(InputRole.Embeddings), g.Input(InputRole.EmbeddingMask)));
    }

    [Fact]
    public void AdditiveSelectFormIsGated()
    {
        var (b, tok, emb, mask) = Inputs(Width);
        b.Output("y", b.Silu(MediaRows.Add(b, tok, emb, mask)));
        var g = b.Build();

        Assert.True(MaskedEmbeddingRows.AreGated(g, g.Input(InputRole.Embeddings), g.Input(InputRole.EmbeddingMask)));
    }

    [Fact]
    public void MultiplyFormIsNotGated()
    {
        // tok·(1 − mask) + emb·mask: a stale NaN row times 0 is still NaN.
        var (b, tok, emb, mask) = Inputs(Width);
        b.Output("y", b.Add(b.Mul(tok, b.Scale(mask, -1f, 1f)), b.Mul(emb, mask)));
        var g = b.Build();

        Assert.False(MaskedEmbeddingRows.AreGated(g, g.Input(InputRole.Embeddings), g.Input(InputRole.EmbeddingMask)));
    }

    [Fact]
    public void SelectOnAnotherConditionOrBranchIsNotGated()
    {
        var (b, tok, emb, mask) = Inputs(Width);
        var other = b.Input("other_mask", InputRole.Other, DataType.F32, new Shape(Dim.Sym(WellKnown.TokenSymbol), 1));
        b.Output("y", b.Emit1("Where", [other, emb, tok]));
        b.Output("z", b.Emit1("Where", [mask, tok, emb]));
        var g = b.Build();

        Assert.False(MaskedEmbeddingRows.AreGated(g, g.Input(InputRole.Embeddings), g.Input(InputRole.EmbeddingMask)));
    }

    [Fact]
    public void OpThatMayMixRowsBeforeTheSelectIsNotGated()
    {
        // Only elementwise ops, slices along the width and row norms count as row-local; a gather of rows could move a stale row's values
        // into a row the mask selects.
        var (b, tok, emb, mask) = Inputs(Width);
        var rows = b.Input("rows", InputRole.Other, DataType.I32, new Shape(Dim.Sym(WellKnown.TokenSymbol)));
        var moved = b.Gather(emb, rows);
        b.Output("y", MediaRows.Replace(b, tok, moved, mask));
        var g = b.Build();

        Assert.False(MaskedEmbeddingRows.AreGated(g, g.Input(InputRole.Embeddings), g.Input(InputRole.EmbeddingMask)));
    }

    private static (GraphBuilder B, Value Tok, Value Emb, Value Mask) Inputs(int embeddingWidth)
    {
        var T = Dim.Sym(WellKnown.TokenSymbol);
        var b = new GraphBuilder(WellKnown.DecodeMultimodalGraph, _ => null);
        var tok = b.Input("tok", InputRole.Other, DataType.F32, new Shape(T, Width));
        var emb = b.Input("embeddings", InputRole.Embeddings, DataType.F32, new Shape(T, embeddingWidth));
        var mask = b.Input("embedding_mask", InputRole.EmbeddingMask, DataType.F32, new Shape(T, 1));
        return (b, tok, emb, mask);
    }
}
