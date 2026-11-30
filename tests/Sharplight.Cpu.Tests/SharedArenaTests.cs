namespace Sharplight.Cpu.Tests;

/// <summary>
/// The memory the CPU segments of one compiled graph share for their transient activations (<see cref="CpuSharedArena"/>, docs/benchmarks.md
/// section 230): announced at compile time, allocated once at the size of the largest, freed with the last holder.
/// </summary>
public sealed unsafe class SharedArenaTests
{
    [Fact]
    public void SegmentsShareOneBlockOfTheLargestSize()
    {
        var arena = new CpuSharedArena();
        Assert.Equal(1000, arena.Announce(1000));
        Assert.Equal(0, arena.Announce(500));
        Assert.Equal(3000, arena.Announce(4000));

        // The smallest segment runs first and still takes the size of the largest.
        var small = arena.Acquire(500);
        var large = arena.Acquire(4000);
        Assert.Same(small, large);
        Assert.Equal(4000, small.Bytes);
        Assert.True(new ReadOnlySpan<byte>(small.Buffer.Ptr, 4000).IndexOfAnyExcept((byte)0) < 0);

        // A larger segment compiled after the first execution gets memory of its own; the earlier ones keep theirs.
        Assert.Equal(4000, arena.Announce(8000));
        var larger = arena.Acquire(8000);
        Assert.NotSame(small, larger);
        Assert.Equal(8000, larger.Bytes);
        small.Release();
        large.Release();
        larger.Release();
    }
}
