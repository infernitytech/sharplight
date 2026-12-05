namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="NativeHeapTrim"/> (#1632): memory the CPU provider freed goes back to the OS on glibc Linux instead of staying in malloc's
/// arenas, where it counted against the AudioModels suite's 24 GB scope until the kernel killed it.
/// </summary>
[Collection(NativeHeapCollection.Name)]
public sealed unsafe class NativeHeapTrimTests
{
    [Fact]
    public void Freed_fragmented_blocks_go_back_to_the_os()
    {
        Assert.SkipUnless(NativeHeapTrim.Enabled, "malloc_trim needs glibc Linux");
        // 96 KiB blocks stay below glibc's initial mmap threshold (128 KiB), so they come from the arenas; a small block kept after each
        // one stops the freed space from coalescing into the arena's top, the part free() trims on its own.
        const int Blocks = 3072;
        const long Block = 96 << 10;
        var big = new nint[Blocks];
        var small = new nint[Blocks];
        for (int i = 0; i < Blocks; i++)
        {
            big[i] = (nint)Mem.Alloc(Block, true);
            small[i] = (nint)Mem.Alloc(64, false);
        }

        foreach (nint p in big)
        {
            Mem.Free((byte*)p);
        }

        try
        {
            long before = AnonymousBytes();
            NativeHeapTrim.Released(Blocks * Block);
            Assert.True(SpinWait.SpinUntil(() => AnonymousBytes() < before - Blocks * Block / 2, TimeSpan.FromSeconds(10)),
                $"anonymous memory {before >> 20} MiB -> {AnonymousBytes() >> 20} MiB after releasing {Blocks * Block >> 20} MiB");
        }
        finally
        {
            foreach (nint p in small)
            {
                Mem.Free((byte*)p);
            }
        }
    }

    [Fact]
    public void A_trim_runs_once_the_threshold_is_released()
    {
        Assert.SkipUnless(NativeHeapTrim.Enabled, "malloc_trim needs glibc Linux");
        NativeHeapTrim.Released(NativeHeapTrim.ThresholdBytes);
        Assert.True(SpinWait.SpinUntil(() => !NativeHeapTrim.TrimPending() && NativeHeapTrim.PendingBytes == 0, TimeSpan.FromSeconds(10)));
        long trims = NativeHeapTrim.Trims;
        NativeHeapTrim.Released(NativeHeapTrim.ThresholdBytes - 1);
        Assert.False(NativeHeapTrim.TrimPending());
        Assert.Equal(trims, NativeHeapTrim.Trims);
        NativeHeapTrim.Released(1);
        Assert.True(SpinWait.SpinUntil(() => NativeHeapTrim.Trims > trims, TimeSpan.FromSeconds(10)));
    }

    /// <summary>The process's resident anonymous memory (<c>RssAnon</c> of /proc/self/status).</summary>
    private static long AnonymousBytes()
    {
        foreach (string line in File.ReadLines("/proc/self/status"))
        {
            if (line.StartsWith("RssAnon:", StringComparison.Ordinal))
            {
                return long.Parse(line.AsSpan(8).Trim().TrimEnd("kB").Trim()) << 10;
            }
        }

        throw new InvalidOperationException("no RssAnon in /proc/self/status");
    }
}
