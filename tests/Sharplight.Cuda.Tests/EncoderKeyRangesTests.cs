using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Key ranges of bidirectional <c>fe</c> on encoder tiles (<c>GraphLowerer.EncoderKeyRanges</c>, #1822): the choices measured on the RTX 4090
/// (128 SMs) and RTX 5090 (170 SMs), docs/benchmarks/1822.md. No device needed.
/// </summary>
public sealed class EncoderKeyRangesTests
{
    [Theory]
    // Blocks just below the compute units stay in one range (the fill rule before #1822 took 2).
    [InlineData(120, 577, 128, 1)]   // DINOv2-B 336 px b1 on the RTX 4090
    [InlineData(160, 577, 170, 1)]   // DINOv2-L 336 px b1 on the RTX 5090 (#1741)
    // Few blocks over enough keys split.
    [InlineData(60, 577, 128, 2)]    // DINOv2-S 336 px b1 on the RTX 4090
    [InlineData(60, 577, 170, 2)]    // DINOv2-S 336 px b1 on the RTX 5090
    [InlineData(8, 4096, 128, 8)]    // cross attention, 4 heads x 128 queries over 4,096 keys (#1693)
    // Blocks just above the compute units split to spare the tail wave (the fill rule took 1).
    [InlineData(132, 1370, 128, 4)]  // DINOv2-S 518 px b1 on the RTX 4090
    // Short keys and full GPUs never split.
    [InlineData(30, 257, 128, 1)]
    [InlineData(240, 577, 128, 1)]
    [InlineData(264, 1370, 128, 1)]
    public void PicksTheMeasuredRanges(long blocks, long keys, long units, int expected)
        => Assert.Equal(expected, GraphLowerer.EncoderKeyRanges(blocks, keys, units));
}
