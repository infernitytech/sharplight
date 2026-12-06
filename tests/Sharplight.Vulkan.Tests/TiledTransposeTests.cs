using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Transposing copies (<c>Contiguous(Permute)</c> whose source's unit-stride axis is not the destination's innermost one) through the 32 x 32
/// shared-memory tiles of <c>TryEmitTiledTranspose</c> (#1950): ESMFold's triangle-multiplication permutes of [P, P, C] pair tensors and
/// ragged / batched / 16-bit variants, bit-exact against the CPU, and the tiled launch ran.
/// </summary>
public sealed class TiledTransposeTests
{
    [Theory]
    [InlineData(new long[] { 96, 96, 128 }, new[] { 2, 0, 1 }, false)]    // triangle multiplication operands [i, k, C] → [C, i, k]
    [InlineData(new long[] { 96, 96, 128 }, new[] { 2, 1, 0 }, false)]    // incoming left operand [k, i, C] → [C, i, k]
    [InlineData(new long[] { 128, 90, 70 }, new[] { 1, 2, 0 }, false)]    // products [C, i, j] → [i, j, C], ragged tiles
    [InlineData(new long[] { 5, 37, 600 }, new[] { 0, 2, 1 }, false)]     // a batch axis outside the tile
    [InlineData(new long[] { 40, 3, 50, 18 }, new[] { 3, 1, 2, 0 }, false)] // batch axes between the tile's axes
    [InlineData(new long[] { 100, 100, 8 }, new[] { 2, 0, 1 }, false)]      // bias [i, j, h] → [h, i, j]
    [InlineData(new long[] { 96, 96, 128 }, new[] { 2, 0, 1 }, true)]     // 2-byte elements
    [InlineData(new long[] { 33, 300, 65 }, new[] { 2, 1, 0 }, true)]
    public void PermutedCopy(long[] shape, int[] perm, bool half)
    {
        Gpu.Require();
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", [.. shape.Select(d => (Dim)d)]);
        var source = half ? b.Emit1("Cast", [b.Scale(x, 2f, 0f)], Attributes.From(("type", DataType.F16.Name))) : b.Scale(x, 2f, 0f);
        var copy = b.Contiguous(b.Permute(source, perm));
        b.Output("y", half ? b.Emit1("Cast", [copy], Attributes.From(("type", DataType.F32.Name))) : copy);
        long n = shape.Aggregate(1L, (acc, d) => acc * d);
        ICompiledSegment? segment = null;
        Diff.Check("TiledTranspose", b.Build(), [new Step(1, 0, (x, Rnd.F(n, 7)))], atol: half ? 2e-3 : 0, rtol: half ? 2e-3 : 0,
            what: $"[{string.Join(", ", shape)}] perm ({string.Join(", ", perm)}){(half ? " f16" : "")}", inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        if (segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.True(names.Any(l => l.Contains("tiled", StringComparison.Ordinal)), $"no tiled transpose among: {string.Join("; ", names)}");
        }
    }
}
