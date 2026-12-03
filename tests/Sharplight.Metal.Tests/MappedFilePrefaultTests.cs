using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The prefault of a mapped model file before Metal wraps it (#932): pieces that are not in the page cache are read through the file
/// first, cached ones are only touched, and a file it cannot open falls back to touching; the ranges Metal will wrap stay locked until
/// the caller unlocks them (#1052). No GPU needed.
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
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page));
            Assert.True(new ReadOnlySpan<byte>(data, (int)length).SequenceEqual(file.Bytes));

            // Everything is cached now: nothing is read again.
            Assert.False(MappedFilePrefault.Run(data, length, file.Path, 0, page));

            // A mapping that starts inside the file (offset of the mapping's first byte in the file) reads the right range.
            Assert.Equal(0, MSync((nint)data, (nuint)length, Invalidate));
            long offset = 3L << 20;
            Assert.True(MappedFilePrefault.Run(data + offset, length - offset, file.Path, offset, page));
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
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page, ranges, locked));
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
            Assert.True(MappedFilePrefault.Run(data, length, file.Path, 0, page, [], locked));
            Assert.Empty(locked);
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
            Assert.False(MappedFilePrefault.Run(data, length, null, 0, Environment.SystemPageSize));
            Assert.False(MappedFilePrefault.Run(data, length, file.Path + ".missing", 0, Environment.SystemPageSize));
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
