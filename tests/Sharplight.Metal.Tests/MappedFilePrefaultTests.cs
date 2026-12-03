using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The prefault of a mapped model file before Metal wraps it (#932): pieces that are not in the page cache are read through the file
/// first, cached ones are only touched, and a file it cannot open falls back to touching; the ranges Metal will wrap stay locked until
/// the caller unlocks them (#1052); the early prefault (#936) locks the weights it is given and hands the locks to the wrap. No GPU needed.
/// </summary>
public sealed unsafe partial class MappedFilePrefaultTests
{
    /// <summary>macOS <c>MS_INVALIDATE</c>: drops the clean cached pages of the range.</summary>
    private const int Invalidate = 2;

    [LibraryImport("libc", EntryPoint = "msync")]
    private static partial int MSync(nint address, nuint length, int flags);

    [LibraryImport("libc", EntryPoint = "mincore")]
    private static partial int MinCore(nint address, nuint length, byte* vector);

    /// <summary>Whether every page of the range is in the page cache.</summary>
    private static bool AllCached(nint start, long bytes, long page)
    {
        nint first = start & ~(nint)(page - 1);
        var vector = new byte[(start + (nint)bytes - first + page - 1) / page];
        fixed (byte* v = vector)
        {
            Assert.Equal(0, MinCore(first, (nuint)(start + (nint)bytes - first), v));
        }

        return vector.All(b => (b & 1) != 0);
    }

    [Fact]
    public void UncachedPiecesAreReadThroughTheFileAndCachedOnesOnlyTouched()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Page-cache eviction (msync MS_INVALIDATE) as on macOS.");
        // Not a whole number of 8 MiB pieces nor of pages.
        using var file = new TempFile((20L << 20) + 12345);
        using var map = MemoryMappedFile.CreateFromFile(file.Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* data = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
        try
        {
            long length = file.Bytes.Length;
            long page = Environment.SystemPageSize;
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page, cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(new ReadOnlySpan<byte>(data, (int)length).SequenceEqual(file.Bytes));

            // Everything is cached now: nothing is read again.
            Assert.False(MappedFilePrefault.Run(data, length, file.Path, 0, page, cancellationToken: TestContext.Current.CancellationToken));

            // A mapping that starts inside the file (offset of the mapping's first byte in the file) reads the right range.
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            long offset = 3L << 20;
            Assert.True(MappedFilePrefault.Run(data + offset, length - offset, file.Path, offset, page, cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(new ReadOnlySpan<byte>(data + offset, (int)(length - offset)).SequenceEqual(file.Bytes.AsSpan((int)offset)));
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    [Fact]
    public void RangesToWrapStayLockedUntilUnlocked()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "MS_INVALIDATE refuses locked pages as on macOS.");
        using var file = new TempFile((20L << 20) + 12345);
        using var map = MemoryMappedFile.CreateFromFile(file.Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* data = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
        try
        {
            long length = file.Bytes.Length;
            long page = Environment.SystemPageSize;
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            // Not page-aligned, and the second one crosses a piece boundary (16 MiB).
            (nint Start, long Bytes)[] ranges = [((nint)data + (1 << 20) + 100, 3L << 20), ((nint)data + (10 << 20), 7L << 20)];
            var locked = new List<(nint Start, long Bytes)>();
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page, ranges, locked, cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(new ReadOnlySpan<byte>(data, (int)length).SequenceEqual(file.Bytes));
            Assert.NotEmpty(locked);
            Assert.All(locked, r => Assert.Equal(0, r.Start % page));
            Assert.Equal(ranges.Sum(r => (r.Start + (nint)r.Bytes) - (r.Start & ~(nint)(page - 1))), locked.Sum(r => r.Bytes));

            // Locked pages stay in the page cache when it drops the file; unlocked ones go.
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.True(AllCached(r.Start, r.Bytes, page)));
            MappedFilePrefault.Unlock(locked);
            Assert.Empty(locked);
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.False(AllCached(r.Start, r.Bytes, page)));

            // No ranges, or no list: nothing is locked.
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page, [], locked, cancellationToken: TestContext.Current.CancellationToken));
            Assert.Empty(locked);
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    [Fact]
    public void EarlyPrefaultLocksTheWeightsAndHandsTheLocksToTheWrap()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "MS_INVALIDATE refuses locked pages as on macOS.");
        using var file = new TempFile((20L << 20) + 12345);
        using var map = MemoryMappedFile.CreateFromFile(file.Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* data = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
        try
        {
            long length = file.Bytes.Length;
            long page = Environment.SystemPageSize;
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            // Two weights 100 KiB apart join; the third, 2 MiB further, is a range of its own.
            var ranges = MappedFileEarlyPrefault.LockRanges([((nint)data + (12 << 20), 1L << 20), ((nint)data + (1 << 20) + 100, 3L << 20),
                ((nint)data + (4 << 20) + 100 + (100 << 10), 2L << 20)]);
            Assert.Equal([((nint)data + (1 << 20) + 100, (5L << 20) + (100 << 10)), ((nint)data + (12 << 20), 1L << 20)], ranges);

            var early = new MappedFileEarlyPrefault((nint)data, length, file.Path, 0, ranges, TestContext.Current.CancellationToken);
            Assert.Contains("file reads", early.Wait().Description);
            Assert.True(new ReadOnlySpan<byte>(data, (int)length).SequenceEqual(file.Bytes));
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.True(AllCached(r.Start, r.Bytes, page)));

            // The wrap takes the locks over; stopping the prefault afterwards leaves them alone.
            var locked = new List<(nint Start, long Bytes)>();
            Assert.True(early.TakeLocks(locked));
            Assert.False(early.TakeLocks(locked));
            early.Stop();
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.True(AllCached(r.Start, r.Bytes, page)));
            MappedFilePrefault.Unlock(locked);
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.False(AllCached(r.Start, r.Bytes, page)));

            // Stopped without a wrap: its locks are released.
            var unused = new MappedFileEarlyPrefault((nint)data, length, file.Path, 0, ranges, TestContext.Current.CancellationToken);
            _ = unused.Wait();
            unused.Stop();
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.All(ranges, r => Assert.False(AllCached(r.Start, r.Bytes, page)));

            // A cancelled compilation reads nothing.
            using var cancelled = new CancellationTokenSource();
            cancelled.Cancel();
            var stopped = new MappedFileEarlyPrefault((nint)data, length, file.Path, 0, ranges, cancelled.Token);
            Assert.Contains("stopped", stopped.Wait().Description);
            Assert.False(stopped.TakeLocks(null));
            stopped.Stop();
            Assert.False(AllCached((nint)data, length, page));
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    [Fact]
    public void SourcesOfCopiedWeightsAreUnlockedAndWrappedRangesStayLocked()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "MS_INVALIDATE refuses locked pages as on macOS.");
        using var file = new TempFile((20L << 20) + 12345);
        using var map = MemoryMappedFile.CreateFromFile(file.Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* data = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
        try
        {
            long length = file.Bytes.Length;
            long page = Environment.SystemPageSize;
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            // As the early prefault (#1307): a wrapped weight, a copied (repacked) one right after it (sharing a page) and a copied one
            // that crosses the 8 MiB piece boundary, all in one lock range.
            nint wrapped = (nint)data + (1 << 20);
            long wrappedBytes = (2L << 20) + 100;
            nint copied = wrapped + (nint)wrappedBytes;
            long copiedBytes = 3L << 20;
            nint crossing = copied + (nint)copiedBytes + (128 << 10);
            long crossingBytes = 4L << 20;
            var ranges = MappedFileEarlyPrefault.LockRanges([(wrapped, wrappedBytes), (copied, copiedBytes), (crossing, crossingBytes)]);
            Assert.Single(ranges);
            var early = new MappedFileEarlyPrefault((nint)data, length, file.Path, 0, ranges, TestContext.Current.CancellationToken);
            Assert.Contains("file reads", early.Wait().Description);

            long unlocked = early.UnlockInside([(copied, copiedBytes), (crossing, crossingBytes)]);
            var locked = new List<(nint Start, long Bytes)>();
            Assert.True(early.TakeLocks(locked));
            long locked0 = locked.Sum(r => r.Bytes);
            // Whole pages of the copied weights go; the page the first one shares with the wrapped weight stays.
            static long InnerPages(nint start, long bytes, long page) =>
                ((start + (nint)bytes) & ~(nint)(page - 1)) - ((start + (nint)(page - 1)) & ~(nint)(page - 1));
            long copiedPages = InnerPages(copied, copiedBytes, page) + InnerPages(crossing, crossingBytes, page);
            Assert.Equal(copiedPages, unlocked);
            Assert.All(locked, r => Assert.Equal(0, r.Start % page));
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.True(AllCached(wrapped, wrappedBytes, page));
            Assert.False(AllCached((crossing + (nint)(page - 1)) & ~(nint)(page - 1), crossingBytes - 2 * page, page));

            // The same on a list the wrap holds: nothing more to unlock there, and a range nobody locked changes nothing.
            Assert.Equal(0, MappedFilePrefault.UnlockInside(locked, [(crossing, crossingBytes), ((nint)data + (16 << 20), 1L << 20)], page));
            Assert.Equal(locked0, locked.Sum(r => r.Bytes));
            Assert.Equal(page, MappedFilePrefault.UnlockInside(locked, [(wrapped, page)], page));
            MappedFilePrefault.Unlock(locked);
            early.Stop();
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            Assert.False(AllCached(wrapped + (nint)page, wrappedBytes - page, page));
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    [Fact]
    public void WithoutAFileThePagesAreOnlyTouched()
    {
        using var file = new TempFile((9L << 20) + 7);
        using var map = MemoryMappedFile.CreateFromFile(file.Path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* data = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref data);
        try
        {
            long length = file.Bytes.Length;
            Assert.False(MappedFilePrefault.Run(data, length, null, 0, Environment.SystemPageSize, cancellationToken: TestContext.Current.CancellationToken));
            Assert.False(MappedFilePrefault.Run(data, length, file.Path + ".missing", 0, Environment.SystemPageSize, cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(new ReadOnlySpan<byte>(data, (int)length).SequenceEqual(file.Bytes));
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
        }
    }

    private sealed class TempFile : IDisposable
    {
        public TempFile(long bytes)
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"sharplight-prefault-{Guid.NewGuid():N}.bin");
            Bytes = new byte[bytes];
            new Random(932).NextBytes(Bytes);
            using (var stream = new FileStream(Path, FileMode.CreateNew, FileAccess.Write))
            {
                stream.Write(Bytes);
                // Clean pages, so that MS_INVALIDATE can drop them.
                stream.Flush(flushToDisk: true);
            }
        }

        public string Path { get; }

        public byte[] Bytes { get; }

        public void Dispose() => File.Delete(Path);
    }
}
