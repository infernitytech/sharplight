using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The gain <see cref="TailSplitModel"/> predicts for the CUDA prefill attention's tail split separates the shapes that measured faster from
/// those that measured slower (benchmarks §242; head size 128 gates at 5 %, above at 4 %).
/// </summary>
public sealed class TailSplitModelTests
{
    /// <summary>SMs, query heads, query tiles, keys per tile, whether the split is taken.</summary>
    [Theory]
    [InlineData(82, 32, 16, 64, true)]
    [InlineData(82, 32, 16, 32, true)]
    [InlineData(82, 16, 16, 64, true)]
    [InlineData(82, 16, 20, 64, false)]
    [InlineData(82, 16, 20, 32, false)]
    [InlineData(82, 16, 28, 64, false)]
    [InlineData(82, 16, 28, 32, true)]
    [InlineData(82, 16, 32, 64, true)]
    [InlineData(82, 24, 16, 32, true)]
    [InlineData(82, 24, 20, 64, false)]
    [InlineData(82, 24, 24, 64, true)]
    [InlineData(82, 40, 16, 64, false)]
    [InlineData(188, 32, 16, 64, false)]
    [InlineData(188, 32, 16, 32, true)]
    [InlineData(188, 24, 16, 64, true)]
    [InlineData(188, 24, 20, 32, false)]
    [InlineData(188, 32, 24, 64, true)]
    [InlineData(188, 32, 28, 64, false)]
    [InlineData(188, 40, 16, 64, true)]
    [InlineData(188, 40, 28, 64, false)]
    [InlineData(188, 48, 16, 64, true)]
    [InlineData(188, 48, 28, 64, true)]
    [InlineData(188, 64, 16, 64, false)]
    [InlineData(128, 32, 16, 64, false)]
    public void GainDecidesMeasuredShapes(int slots, int heads, int tiles, int tileKeys, bool split)
    {
        double gain = TailSplitModel.Gain(slots, heads, tiles, tileKeys);
        Assert.Equal(split, gain >= (tileKeys == 64 ? 0.05 : 0.04));
    }

    [Fact]
    public void GainIsTheReplayOfTheScheduler()
    {
        // bench/s141_tail_sim.py: 82 SMs, 32 heads, 2,048 rows after 6,144 keys: -7.6 %; a full last wave: nothing to split.
        Assert.Equal(0.076, TailSplitModel.GainAt(82, 32, 16, 64, 6144), 0.001);
        Assert.Equal(0.051, TailSplitModel.GainAt(188, 32, 16, 64, 6144), 0.001);
        Assert.Equal(0.0, TailSplitModel.GainAt(188, 16, 16, 64, 14336));
    }
}
