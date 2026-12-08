using Sharplight.Shaders.Lowering;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// gemm_kq_native's weight tiles and K split (#2191, <c>GraphLowerer.NativeKQuantOneRoundTiling</c>): the smallest split, then the narrowest
/// tile of 64, 128 or 256 weight rows whose grid fills half to all of the SMs in one round, then the largest split of that tile still in
/// one round (#2375); none (the 64-row rule before #2191) where no tile does. Shapes of Qwen3.8-27B (Q4Z_G32) on the 188-SM RTX PRO 6000
/// and the 82-SM RTX PRO 4500, of Qwen3-8B on the 128-SM RTX 4090 and the 170-SM RTX 5090.
/// </summary>
public sealed class KQuantTilingTests
{
    [Theory]
    [InlineData(16384, 188, 4, null, 128, 1)]     // linear-attention in_proj [5120 → 10240 + 6144]: 256 64-row tiles would take two rounds
    [InlineData(14336, 188, 4, null, 128, 1)]     // q / k / v [5120 → 12288 + 1024 + 1024]: before, split in two (448 blocks)
    [InlineData(17408, 188, 4, null, 128, 1)]     // gate alone
    [InlineData(34816, 188, 4, 1, 256, 1)]        // the dual gate / up form, with the split of its matrices' own launches
    [InlineData(5120, 188, 4, null, 64, 2)]       // down [17408 → 5120]: as before
    [InlineData(12288, 82, 4, null, 256, 1)]
    [InlineData(12288, 188, 4, null, 128, 1)]
    [InlineData(4096, 128, 4, null, 64, 2)]       // RTX 4090 down [12288 → 4096] / o [4096 → 4096]: 64 blocks would leave half the SMs idle
    [InlineData(6144, 128, 4, null, 64, 1)]       // q / k / v [4096 → 4096 + 1024 + 1024]: 96 blocks, split in two would take two rounds
    [InlineData(12288, 128, 4, null, 128, 1)]
    [InlineData(2048, 128, 4, null, 64, 4)]       // 32 tiles: split 2 reaches half the SMs, split 4 fills them
    [InlineData(2048, 128, 3, null, 64, 3)]       // ... up to the largest split the K steps allow
    [InlineData(4096, 128, 4, 1, 64, 1)]          // a fixed split (the dual form's) stays
    [InlineData(4096, 170, 4, null, 64, 2)]       // RTX 5090 down: split 3 would take two rounds
    public void OneRoundOfBlocks(long weightRows, long sms, int maxSplit, int? split, int columns, int expectedSplit)
    {
        var tiling = GraphLowerer.NativeKQuantOneRoundTiling(weightRows, 1, sms, maxSplit, _ => true, split);
        Assert.Equal((columns, expectedSplit), tiling);
        long blocks = (weightRows + columns - 1) / columns * expectedSplit;
        Assert.InRange(blocks * 2, sms, 2 * sms);
    }

    [Fact]
    public void NoTilingWhereNoGridFillsHalfTheSmsInOneRound()
    {
        // 336 rows (six 64-row tiles) at most split in two; or tiles of 128 / 256 rows that would straddle a multi-output member.
        Assert.Null(GraphLowerer.NativeKQuantOneRoundTiling(336, 1, 188, 2, _ => true));
        Assert.Null(GraphLowerer.NativeKQuantOneRoundTiling(16384, 1, 188, 1, columns => columns == GraphLowerer.NativeKQuantColumns));
        // The dual form keeps its matrices' split: 34816 rows split in two fill no round.
        Assert.Null(GraphLowerer.NativeKQuantOneRoundTiling(34816, 1, 188, 4, _ => true, 2));
    }
}
