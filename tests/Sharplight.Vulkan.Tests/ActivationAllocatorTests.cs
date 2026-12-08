using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Scratch tensors in the activation arena avoid memory freed within <see cref="ActivationAllocator.FreshLevels"/> dependency levels while older free memory
/// or its free top fits, so a new value's writer does not wait for the old value's last readers (#589), and grows no earlier than plain
/// first fit.
/// </summary>
public sealed class ActivationAllocatorTests
{
    [Theory]
    [InlineData(0, true)]
    [InlineData(2, false)]
    public void Plain_first_fit_reuses_the_block_just_freed(int freshLevels, bool scratch)
    {
        // Without fresh levels, and for values (not scratch) always.
        var alloc = new ActivationAllocator(freshLevels);
        long a = alloc.Allocate("a", 1024);
        alloc.Allocate("b", 1024);
        alloc.Allocate("c", 1024);
        alloc.Level = 1;
        alloc.Free("c");
        alloc.Free("a");
        Assert.Equal(a, alloc.Allocate("d", 1024, scratch));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Bytes_freed_as_not_fresh_are_taken_at_once(bool fresh)
    {
        // The split-K partials of a device that orders every launch (#2453): the next matmul's take the same place.
        var alloc = new ActivationAllocator(2);
        alloc.Allocate("x", 1024);
        long first = alloc.Allocate("partials", 4096, scratch: true);
        alloc.Allocate("keep", 1024);
        long spare = alloc.Allocate("spare", 4096);
        alloc.Free("spare");
        alloc.Level = 3;   // the spare bytes above "keep" are old now
        alloc.Free("partials", owner: 0, fresh);
        Assert.Equal(fresh ? spare : first, alloc.Allocate("next", 4096, scratch: true));
    }

    [Fact]
    public void Freed_neighbours_coalesce_into_one_block()
    {
        // a | b | c | d: freeing a and c, then b, leaves one free block a..c that a value of all three fits (#1952: the local merge).
        var alloc = new ActivationAllocator(0);
        long a = alloc.Allocate("a", 1024);
        alloc.Allocate("b", 2048);
        alloc.Allocate("c", 1024);
        alloc.Allocate("d", 1024);
        alloc.Free("a");
        alloc.Free("c");
        alloc.Free("b");
        Assert.Equal(a, alloc.Allocate("e", 4096));
        Assert.Equal(5 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Older_free_block_is_taken_before_a_fresh_one()
    {
        var alloc = new ActivationAllocator(1);
        long old = alloc.Allocate("old", 1024, scratch: true);
        long fresh = alloc.Allocate("fresh", 1024, scratch: true);
        alloc.Allocate("keep", 1024, scratch: true);
        alloc.Level = 1;
        alloc.Free("old");
        alloc.Level = 2;
        alloc.Free("fresh");
        Assert.Equal(old, alloc.Allocate("c", 1024, scratch: true));
        // Once the levels have moved on, the formerly fresh block is old too.
        alloc.Level = 3;
        Assert.Equal(fresh, alloc.Allocate("d", 1024, scratch: true));
        Assert.Equal(3 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Free_top_below_the_high_water_is_taken_before_a_fresh_block()
    {
        var alloc = new ActivationAllocator(1);
        alloc.Allocate("fresh", 1024, scratch: true);
        alloc.Allocate("keep", 1024, scratch: true);
        alloc.Allocate("top", 1024, scratch: true);
        alloc.Level = 1;
        alloc.Free("top");
        alloc.Level = 3;
        alloc.Free("fresh");
        Assert.Equal(2 * 1024, alloc.Allocate("c", 1024, scratch: true));
        Assert.Equal(3 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Fresh_block_is_taken_rather_than_growing_the_arena()
    {
        var alloc = new ActivationAllocator(2);
        long a = alloc.Allocate("a", 1024, scratch: true);
        alloc.Allocate("b", 1024, scratch: true);
        alloc.Level = 5;
        alloc.Free("a");
        Assert.Equal(a, alloc.Allocate("c", 1024, scratch: true));
        Assert.Equal(2 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Merged_block_is_as_fresh_as_its_freshest_part()
    {
        var alloc = new ActivationAllocator(1);
        alloc.Allocate("a", 1024, scratch: true);
        alloc.Allocate("b", 1024, scratch: true);
        alloc.Allocate("keep", 1024, scratch: true);
        alloc.Allocate("old", 2048, scratch: true);
        alloc.Allocate("keep2", 1024, scratch: true);
        alloc.Level = 1;
        alloc.Free("a");
        alloc.Free("old");
        alloc.Level = 2;
        alloc.Free("b");
        // a + b form one fresh 2 KiB block at 0; the old 2 KiB block after "keep" is preferred.
        Assert.Equal(3 * 1024, alloc.Allocate("c", 2048, scratch: true));
    }

    [Fact]
    public void Scratch_skips_the_fresh_part_of_a_coalesced_block()
    {
        var alloc = new ActivationAllocator(1);
        alloc.Allocate("old", 2048);
        alloc.Allocate("fresh", 1024);
        alloc.Allocate("keep", 1024);
        alloc.Level = 1;
        alloc.Free("old");
        alloc.Level = 2;
        alloc.Free("fresh");
        // One free block [0, 3072): its first 2 KiB were freed a level ago, the rest just now.
        Assert.Equal(0, alloc.Allocate("s", 2048, scratch: true));
        alloc.Free("s");
        alloc.Allocate("s2", 2048, scratch: true);
        Assert.Equal(4 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Values_avoid_fresh_blocks_but_not_through_the_free_top()
    {
        var alloc = new ActivationAllocator(1, freshValues: true);
        alloc.Allocate("fresh", 1024);
        alloc.Allocate("keep", 1024);
        alloc.Allocate("old", 1024);
        alloc.Allocate("keep2", 1024);
        alloc.Allocate("top", 1024);
        alloc.Level = 1;
        alloc.Free("old");
        alloc.Free("top");
        alloc.Level = 2;
        alloc.Free("fresh");
        Assert.Equal(2 * 1024, alloc.Allocate("v", 1024));
        // No older block left: a value takes the fresh block rather than the free top (scratch would take the top).
        Assert.Equal(0, alloc.Allocate("w", 1024));
        Assert.Equal(5 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Bytes_whose_accesses_are_settled_are_not_fresh()
    {
        // #595: bytes only ancestors of the writer touched are reused as in plain first fit; the others stay fresh.
        var alloc = new ActivationAllocator(2, freshValues: true) { Settled = owner => (string)owner == "ancestor" };
        long settled = alloc.Allocate("settled", 1024);
        long unrelated = alloc.Allocate("unrelated", 1024);
        alloc.Allocate("keep", 1024);
        long old = alloc.Allocate("old", 1024);
        alloc.Allocate("keep2", 1024);
        alloc.Level = 1;
        alloc.Free("old", "sibling");
        alloc.Level = 5;
        alloc.Free("unrelated", "sibling");
        alloc.Free("settled", "ancestor");
        // [0, 2048) is one free block; its first half is settled, its second half fresh.
        Assert.Equal(settled, alloc.Allocate("v", 1024));
        Assert.Equal(old, alloc.Allocate("w", 1024));
        Assert.Equal(unrelated, alloc.Allocate("x", 1024, scratch: true));
        Assert.Equal(5 * 1024, alloc.HighWater);
    }

    [Fact]
    public void Bytes_freed_without_an_owner_stay_fresh()
    {
        var alloc = new ActivationAllocator(2, freshValues: true) { Settled = _ => true };
        alloc.Allocate("fresh", 1024);
        alloc.Allocate("keep", 1024);
        long old = alloc.Allocate("old", 1024);
        alloc.Allocate("keep2", 1024);
        alloc.Level = 1;
        alloc.Free("old");
        alloc.Level = 5;
        alloc.Free("fresh");
        Assert.Equal(old, alloc.Allocate("v", 1024));
    }
}
