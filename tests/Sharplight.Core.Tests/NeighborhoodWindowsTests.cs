using Xunit;
using Sharplight.Architectures;

namespace Sharplight.Core.Tests;

/// <summary>
/// DiNAT's neighborhood windows (#971) against NATTEN: the expected starts and bias offsets are NATTEN's <c>get_window_start</c> / <c>get_pb_start</c>, whose
/// replica gave scores identical to <c>natten2dqkrpb</c> (natten 0.17.1) on random grids.
/// </summary>
public class NeighborhoodWindowsTests
{
    [Theory]
    [InlineData(9, 3, 1, new[] { 0, 0, 1, 2, 3, 4, 5, 6, 6 }, new[] { 2, 1, 1, 1, 1, 1, 1, 1, 0 })]
    [InlineData(23, 7, 3, new[] { 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2, 3, 4 },
        new[] { 6, 6, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0 })]
    [InlineData(22, 5, 4, new[] { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5 },
        new[] { 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0 })]
    [InlineData(15, 5, 3, new[] { 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2 }, new[] { 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0 })]
    public void StartsAndBiasOffsetsAreNattens(int length, int kernel, int dilation, int[] starts, int[] biases)
    {
        Assert.Equal(starts, Enumerable.Range(0, length).Select(i => NeighborhoodWindows.Start(i, length, kernel, dilation)));
        Assert.Equal(biases, Enumerable.Range(0, length).Select(i => NeighborhoodWindows.BiasStart(i, length, kernel, dilation)));
    }

    [Theory]
    [InlineData(7, 7, 7, 1)]
    [InlineData(15, 17, 5, 3)]
    [InlineData(40, 33, 7, 4)]
    [InlineData(220, 220, 11, 20)]
    public void EveryWindowHoldsTheQueryAndStaysOnItsDilatedGrid(int height, int width, int kernel, int dilation)
    {
        int kk = kernel * kernel;
        var keys = NeighborhoodWindows.Keys(height, width, kernel, dilation, 0, height * width);
        var biases = NeighborhoodWindows.Biases(height, width, kernel, dilation, 0, height * width);
        int side = (2 * kernel) - 1;
        for (int q = 0; q < height * width; q++)
        {
            var window = keys.AsSpan(q * kk, kk).ToArray();
            Assert.Contains(q, window);
            Assert.Equal(kk, window.Distinct().Count());
            Assert.All(window, k => Assert.True(k >= 0 && k < height * width && (k / width) % dilation == (q / width) % dilation && (k % width) % dilation == (q % width) % dilation));

            // The query's own key sits at the table's centre (relative offset 0, 0).
            int self = Array.IndexOf(window, q);
            Assert.Equal(((kernel - 1) * side) + kernel - 1, biases[(q * kk) + self]);
        }

        // A chunk of queries is the same slice of the whole table.
        Assert.Equal(keys.AsSpan(5 * kk, 3 * kk).ToArray(), NeighborhoodWindows.Keys(height, width, kernel, dilation, 5, 3));
    }
}
