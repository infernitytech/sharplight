using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// gemm_kq_native's warps along the token rows (<c>SHARPLIGHT_NATIVE_KQ_WM</c>, #1578): <c>KQ_WM</c> 2 needs each warp's half of the tile
/// to be whole 16-row fragments, so the switch applies to 32- and 64-row tiles only; 16- and 48-row tiles (KQ_TM 8 / 24) keep 1.
/// </summary>
public sealed class KQuantWarpRowsTests
{
    [Theory]
    [InlineData(16, 2, 1)]
    [InlineData(32, 2, 2)]
    [InlineData(48, 2, 1)]
    [InlineData(64, 2, 2)]
    [InlineData(32, 1, 1)]
    [InlineData(64, 1, 1)]
    [InlineData(64, null, 1)]
    [InlineData(48, null, 1)]
    [InlineData(64, 4, 1)]
    public void WarpRowsFitTheTile(int tileRows, int? requested, int expected)
    {
        int wm = GraphLowerer.NativeKQuantWarpRows(tileRows, requested);
        Assert.Equal(expected, wm);
        Assert.True(tileRows / wm >= 16 && tileRows / wm % 16 == 0, $"KQ_TM {tileRows / wm} for {tileRows}-row tiles");
    }
}
