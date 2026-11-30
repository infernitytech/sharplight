using System.Runtime.InteropServices;
using Sharplight.Runtime.Experts;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The expert readers (io_uring where the kernel allows it, positional reads on threads) read the same bytes as a plain file read.</summary>
public sealed unsafe class ExpertReaderTests
{
    private const int FileBytes = (3 << 20) + 12345;

    [Fact]
    public void ThreadsReadTheFileBytes() => _ = AssertReadsMatch(ExpertReaders.CreateThreads(4));

    /// <summary>
    /// The diagnostic bandwidth limit and latency (<see cref="ExpertReaders.ReadLimitVariable"/>, <see cref="ExpertReaders.ReadLatencyVariable"/>)
    /// read the same bytes, no faster than the emulated drive.
    /// </summary>
    [Fact]
    public void ALimitedReaderReadsTheFileBytesAtTheEmulatedSpeed()
    {
        const double BytesPerSecond = 100e6;
        var watch = System.Diagnostics.Stopwatch.StartNew();
        long bytes = AssertReadsMatch(new ThreadPoolExpertReader(4, BytesPerSecond, 0.002));
        double seconds = watch.Elapsed.TotalSeconds;
        Assert.True(seconds >= 0.95 * bytes / BytesPerSecond, $"{bytes} bytes in {seconds:0.000} s");
        Assert.Contains("limited to 100 MB/s, 2000 us latency", new ThreadPoolExpertReader(1, BytesPerSecond, 0.002).Name, StringComparison.Ordinal);
    }

    [Fact]
    public void IoUringReadsTheFileBytes()
    {
        var reader = ExpertReaders.TryCreateIoUring(16, out string? reason);
        if (reader is null)
        {
            Assert.Skip($"io_uring is unavailable here: {reason}");
        }

        _ = AssertReadsMatch(reader);
    }

    /// <summary>
    /// The ring has room for <see cref="ExpertReadTuning.MaxDepth"/> reads and caps the reads in flight in software: it widens up to that room,
    /// never narrower, and keeps reading the right bytes.
    /// </summary>
    [Fact]
    public void IoUringWidensUpToItsRoom()
    {
        var reader = ExpertReaders.TryCreateIoUring(2, out string? reason);
        if (reader is null)
        {
            Assert.Skip($"io_uring is unavailable here: {reason}");
        }

        Assert.Equal(2, reader.Depth);
        Assert.True(reader.TryWiden(8));
        Assert.True(reader.TryWiden(3));   // never narrower
        Assert.Equal(8, reader.Depth);
        Assert.StartsWith("io_uring qd8", reader.Name, StringComparison.Ordinal);
        Assert.True(reader.TryWiden(1000));   // as far as the ring has room
        Assert.Equal(ExpertReadTuning.MaxDepth, reader.Depth);
        Assert.False(reader.TryWiden(ExpertReadTuning.MaxDepth + 1));
        _ = AssertReadsMatch(reader);
    }

    /// <summary>
    /// The emulated latency on the ring (a kernel timeout linked ahead of every read) reads the same bytes and holds each read's place in
    /// flight for the latency: 25 reads 4 at a time take at least 7 latencies.
    /// </summary>
    [Fact]
    public void IoUringWithALatencyReadsTheFileBytesAfterTheLatency()
    {
        const double Latency = 0.02;
        var reader = ExpertReaders.TryCreateIoUring(4, out string? reason, Latency);
        if (reader is null)
        {
            Assert.Skip($"io_uring is unavailable here: {reason}");
        }

        Assert.Contains("20000 us latency", reader.Name, StringComparison.Ordinal);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        _ = AssertReadsMatch(reader);
        double seconds = watch.Elapsed.TotalSeconds;
        Assert.True(seconds >= 0.95 * 7 * Latency, $"{seconds:0.000} s");
    }

    /// <summary>
    /// The emulated bandwidth on the ring reads the same bytes no faster than one channel of that bandwidth delivers them, and a batch's
    /// pacing does not depend on the queue depth.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(16)]
    public void IoUringWithABandwidthLimitPacesTheReads(int depth)
    {
        const double BytesPerSecond = 10e6;
        var reader = ExpertReaders.TryCreateIoUring(depth, out string? reason, bytesPerSecond: BytesPerSecond);
        if (reader is null)
        {
            Assert.Skip($"io_uring is unavailable here: {reason}");
        }

        Assert.Contains("limited to 10 MB/s", reader.Name, StringComparison.Ordinal);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        long bytes = AssertReadsMatch(reader);
        double seconds = watch.Elapsed.TotalSeconds;
        Assert.True(seconds >= 0.95 * bytes / BytesPerSecond, $"{seconds:0.000} s for {bytes} bytes");
    }

    /// <summary>The default reader is io_uring where it works and the threads otherwise, and says why it fell back.</summary>
    [Fact]
    public void TheDefaultReaderFallsBackToThreads()
    {
        var messages = new List<string>();
        using var reader = ExpertReaders.CreateDefault(messages.Add);
        bool ring = ExpertReaders.TryCreateIoUring(4, out _) is { } probe && Dispose(probe);
        Assert.StartsWith(ring ? "io_uring" : "threads", reader.Name, StringComparison.Ordinal);
        Assert.Equal(!ring && OperatingSystem.IsLinux(), messages.Count == 1);
    }

    private static bool Dispose(IExpertReader reader)
    {
        reader.Dispose();
        return true;
    }

    /// <returns>The bytes read.</returns>
    private static long AssertReadsMatch(IExpertReader reader)
    {
        using var _ = reader;
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-reader-{Guid.NewGuid():N}.bin");
        var data = new byte[FileBytes];
        new Random(7).NextBytes(data);
        File.WriteAllBytes(path, data);
        try
        {
            using var file = reader.Open(path);
            Assert.Equal(FileBytes, file.Length);
            long alignment = Math.Max(1, file.Alignment);
            var random = new Random(3);
            // Aligned ranges anywhere in the file, the last one running past its end (it returns the bytes up to the end).
            var ranges = Enumerable.Range(0, 24)
                .Select(i => (Offset: random.Next(0, FileBytes / (int)alignment) * alignment, Length: (random.Next(1, 64) * 16384L + alignment - 1) / alignment * alignment))
                .Append((Offset: (FileBytes - 5000) / alignment * alignment, Length: 3 * alignment + 8192))
                .ToList();
            long total = ranges.Sum(r => r.Length);
            long bytesRead;
            byte* buffer = (byte*)NativeMemory.AlignedAlloc((nuint)total, 4096);
            try
            {
                var reads = new List<ExpertRead>();
                long at = 0;
                foreach (var (offset, length) in ranges)
                {
                    reads.Add(new ExpertRead(file, offset, (int)length, ExpertReadDestination.Host((nint)(buffer + at))));
                    at += length;
                }

                var batch = reader.Submit(CollectionsMarshal.AsSpan(reads));
                batch.Wait();
                bytesRead = batch.BytesRead;
                Assert.True(batch.IsCompleted);
                Assert.Equal(ranges.Sum(r => Math.Min(r.Length, FileBytes - r.Offset)), batch.BytesRead);
                at = 0;
                foreach (var (offset, length) in ranges)
                {
                    int valid = (int)Math.Min(length, FileBytes - offset);
                    Assert.True(new ReadOnlySpan<byte>(buffer + at, valid).SequenceEqual(data.AsSpan((int)offset, valid)), $"range at {offset}");
                    at += length;
                }

                return bytesRead;
            }
            finally
            {
                NativeMemory.AlignedFree(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
