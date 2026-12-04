using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The fragmented model file check (#938, Linux #947).</summary>
public sealed class ModelFileFragmentationTests : IDisposable
{
    // Linux temp folders are often tmpfs, which has no extents: the files go next to the test binaries there (a disk-backed filesystem).
    private readonly string _dir = OperatingSystem.IsLinux()
        ? Directory.CreateDirectory(Path.Combine(AppContext.BaseDirectory, "sl-frag-" + Guid.NewGuid().ToString("N"))).FullName
        : Directory.CreateTempSubdirectory("sl-frag-").FullName;

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (IOException)
        {
        }
    }

    [Fact]
    public void FreshFileIsAFewExtents()
    {
        string path = Write("fresh.bin", 32L << 20);
        var result = ModelFileFragmentation.Measure(path);
        if (!ModelFileFragmentation.IsSupported)
        {
            Assert.Null(result);
            return;
        }

        Assert.NotNull(result);
        Assert.Equal(32L << 20, result.FileBytes);
        Assert.Equal(32L << 20, result.ScannedBytes);
        Assert.InRange(result.Extents, 1, 64);
        Assert.False(result.IsFragmented);
    }

    [Fact]
    public void FreshFileNotYetWrittenBackIsMeasured()
    {
        // #1128: a file still in the page cache was one DELALLOC extent on btrfs (no extents counted) until Measure passed FIEMAP_FLAG_SYNC.
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        string path = Path.Combine(_dir, "unsynced.bin");
        var bytes = new byte[8 << 20];
        new Random(1128).NextBytes(bytes);
        File.WriteAllBytes(path, bytes);

        var result = ModelFileFragmentation.Measure(path);
        Assert.SkipWhen(result is null, "the test folder's filesystem has no FIEMAP");
        Assert.NotNull(result);
        Assert.Equal(8L << 20, result.ScannedBytes);
        Assert.InRange(result.Extents, 1, 64);
        Assert.False(result.IsFragmented);
    }

    [Fact]
    public void CompressibleFreshFileIsNullOrWhole()
    {
        // btrfs with compress= stores compressible data as 128 KiB ENCODED extents: such a file says nothing about the disk and gives null;
        // filesystems without compression measure it like any other file.
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        string path = Path.Combine(_dir, "compressible.bin");
        File.WriteAllBytes(path, new byte[8 << 20]);

        var result = ModelFileFragmentation.Measure(path);
        if (result is not null)
        {
            Assert.False(result.IsFragmented);
            Assert.True(result.ScannedBytes == 0 || result.Extents >= 1);
        }
    }

    [Fact]
    public void ScanStopsAtMaxBytes()
    {
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        string path = Write("part.bin", 8L << 20);
        var result = ModelFileFragmentation.Measure(path, maxBytes: 1L << 20);
        Assert.NotNull(result);
        Assert.Equal(1L << 20, result.ScannedBytes);
        Assert.Equal(8L << 20, result.EstimatedExtents / result.Extents * (1L << 20));
    }

    [Fact]
    public void InterleavedWritesAreManyExtents()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux(), "interleaved synced writes give separate extents on Linux filesystems");
        const int block = 64 << 10;
        const int blocks = 256;
        string a = Path.Combine(_dir, "a.bin");
        string b = Path.Combine(_dir, "b.bin");
        var chunk = new byte[block];
        using (var first = new FileStream(a, FileMode.CreateNew))
        using (var second = new FileStream(b, FileMode.CreateNew))
        {
            for (int i = 0; i < blocks; i++)
            {
                foreach (var stream in (FileStream[])[first, second])
                {
                    Random.Shared.NextBytes(chunk);
                    stream.Write(chunk);
                    stream.Flush(flushToDisk: true);
                }
            }
        }

        var result = ModelFileFragmentation.Measure(a);
        Assert.SkipWhen(result is null, "the test folder's filesystem has no FIEMAP");
        Assert.NotNull(result);
        Assert.Equal((long)block * blocks, result.FileBytes);
        Assert.Equal((long)block * blocks, result.ScannedBytes);
        // Where the allocator puts each block varies with what else is written meanwhile; filefrag (e2fsprogs) counts by the same rule.
        // Usually one extent per block or fewer, but under load (btrfs on a busy disk) the allocator may split one synced 64 KiB write
        // across free-space holes (#1562 saw 258 for 256 blocks), so the only hard upper bound is one extent per 4 KiB page.
        Assert.InRange(result.Extents, 2, (long)block * blocks / 4096);
        if (FileFragCount(a) is { } expected)
        {
            Assert.Equal(expected, result.Extents);
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{result.Extents} extents, {result.AverageExtentBytes >> 10} KiB average");
    }

    [Fact]
    public void FileOnTmpfsGivesNull()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux() && Directory.Exists("/dev/shm"), "needs /dev/shm");
        string path = Path.Combine("/dev/shm", "sl-frag-" + Guid.NewGuid().ToString("N"));
        try
        {
            File.WriteAllBytes(path, new byte[1 << 20]);
            Assert.Null(ModelFileFragmentation.Measure(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void MissingFileGivesNull() => Assert.Null(ModelFileFragmentation.Measure(Path.Combine(_dir, "missing.gguf")));

    [Fact]
    public void SmallFilesAreNeverReported()
    {
        Write("model.safetensors", 4L << 20);
        Assert.Empty(ModelFileFragmentation.FindFragmented(_dir));
        Assert.Empty(ModelFileFragmentation.FindFragmented(Path.Combine(_dir, "model.safetensors")));
    }

    [Theory]
    [InlineData(5_000_000_000L, 1L << 30, 131_072L, true)] // the #932 file: 8 KiB pieces
    [InlineData(5_000_000_000L, 1L << 30, 20L, false)] // a converter-written .slm: tens of MB per piece
    [InlineData(5_000_000_000L, 1L << 30, 1_536L, false)] // #1053: 0.7 MiB pieces read at full speed
    [InlineData(5_000_000_000L, 1L << 30, 1_024L, false)] // 1 MiB pieces
    [InlineData(5_000_000_000L, 1L << 30, 8_192L, false)] // exactly 128 KiB: 1.8-2.2 GB/s, not reported
    [InlineData(5_000_000_000L, 1L << 30, 16_384L, true)] // 64 KiB pieces: up to 2.5x slower
    [InlineData(500_000_000L, 500_000_000L, 60_000L, false)] // too small to matter
    [InlineData(5_000_000_000L, 16L << 20, 2_048L, false)] // too little scanned to judge
    public void FragmentedMeansLargeFileWithSmallPieces(long fileBytes, long scanned, long extents, bool fragmented)
    {
        var result = new FileFragmentation("m.gguf", fileBytes, scanned, extents);
        Assert.Equal(fragmented, result.IsFragmented);
    }

    [Fact]
    public void WarningNamesTheFileAndTheFix()
    {
        var result = new FileFragmentation("/models/m.gguf", 4_920_739_232L, 1L << 30, 131_072L);
        string text = result.Describe();
        Assert.StartsWith(ModelFileFragmentation.WarningPrefix, text, StringComparison.Ordinal);
        Assert.Contains("/models/m.gguf", text, StringComparison.Ordinal);
        Assert.Contains("4.9 GB", text, StringComparison.Ordinal);
        Assert.Contains("8 KiB", text, StringComparison.Ordinal);
        Assert.Contains("cp ", text, StringComparison.Ordinal);
        Assert.Equal(600_676L, result.EstimatedExtents);
    }

    [Fact]
    public void NearlyFullVolumeSaysFreeSpaceFirst()
    {
        var full = new FileFragmentation("/models/m.gguf", 4_920_739_232L, 1L << 30, 131_072L)
        {
            VolumeFreeBytes = 20_000_000_000L,
            VolumeTotalBytes = 245_000_000_000L,
        };
        Assert.True(full.IsVolumeNearlyFull);
        string text = full.Describe();
        Assert.Contains("nearly full (20.0 GB free)", text, StringComparison.Ordinal);
        Assert.Contains("free disk space first", text, StringComparison.Ordinal);
        Assert.Contains("cp ", text, StringComparison.Ordinal);

        var roomy = full with { VolumeFreeBytes = 100_000_000_000L };
        Assert.False(roomy.IsVolumeNearlyFull);
        Assert.DoesNotContain("nearly full", roomy.Describe(), StringComparison.Ordinal);

        // Room for less than two copies counts as full whatever the share; unknown free space never does.
        Assert.True((roomy with { VolumeTotalBytes = 10_000_000_000_000L, VolumeFreeBytes = 9_000_000_000L }).IsVolumeNearlyFull);
        Assert.False(new FileFragmentation("/models/m.gguf", 4_920_739_232L, 1L << 30, 131_072L).IsVolumeNearlyFull);
    }

    [Fact]
    public void MeasureReportsTheVolume()
    {
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        var result = ModelFileFragmentation.Measure(Write("volume.bin", 4L << 20));
        Assert.NotNull(result);
        Assert.NotNull(result.VolumeFreeBytes);
        Assert.InRange(result.VolumeTotalBytes ?? 0, result.VolumeFreeBytes.Value, long.MaxValue);
    }

    [Fact]
    public void LoadCheckWarnsOncePerFile()
    {
        string? path = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_FRAGMENTED_FILE");
        Assert.SkipWhen(string.IsNullOrEmpty(path) || !File.Exists(path), "SHARPLIGHT_TEST_FRAGMENTED_FILE names no file");
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        var lines = new System.Collections.Concurrent.ConcurrentQueue<string>();
        for (int i = 0; i < 2; i++)
        {
            ModelFileFragmentation.StartCheck(path!, null, lines.Enqueue);
            Thread.Sleep(TimeSpan.FromSeconds(2)); // the check runs in the background, ≤ 250 ms per file
        }

        Assert.Single(lines, l => l.Contains(Path.GetFullPath(path!), StringComparison.Ordinal));
    }

    /// <summary>A file known to be fragmented (on the Mac mini: ~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf, #932).</summary>
    [Fact]
    public void KnownFragmentedFileIsFound()
    {
        string? path = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_FRAGMENTED_FILE");
        Assert.SkipWhen(string.IsNullOrEmpty(path) || !File.Exists(path), "SHARPLIGHT_TEST_FRAGMENTED_FILE names no file");
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS and Linux only");
        var started = System.Diagnostics.Stopwatch.StartNew();
        var found = ModelFileFragmentation.FindFragmented(Path.GetDirectoryName(path)!);
        Assert.InRange(started.Elapsed.TotalSeconds, 0, 2);
        var result = Assert.Single(found, f => f.Path == Path.GetFullPath(path!));
        Assert.True(result.AverageExtentBytes < 64 << 10, result.Describe());
        TestContext.Current.TestOutputHelper?.WriteLine($"{result.Describe()} [{result.ScannedBytes >> 20} MiB scanned, {started.ElapsedMilliseconds} ms]");
    }

    /// <summary>The extents <c>filefrag</c> reports for a file, or null without it.</summary>
    private static long? FileFragCount(string path)
    {
        string? tool = new[] { "/usr/sbin/filefrag", "/sbin/filefrag", "/usr/bin/filefrag" }.FirstOrDefault(File.Exists);
        if (tool is null)
        {
            return null;
        }

        var start = new System.Diagnostics.ProcessStartInfo(tool) { RedirectStandardOutput = true, UseShellExecute = false };
        start.ArgumentList.Add(path);
        using var process = System.Diagnostics.Process.Start(start)!;
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        var match = System.Text.RegularExpressions.Regex.Match(output, @": (\d+) extents? found");
        return process.ExitCode == 0 && match.Success ? long.Parse(match.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture) : null;
    }

    private string Write(string name, long bytes)
    {
        string path = Path.Combine(_dir, name);
        var chunk = new byte[1 << 20];
        Random.Shared.NextBytes(chunk);
        using (var stream = new FileStream(path, FileMode.CreateNew))
        {
            for (long written = 0; written < bytes; written += chunk.Length)
            {
                stream.Write(chunk, 0, (int)Math.Min(chunk.Length, bytes - written));
            }

            stream.Flush(flushToDisk: true);
        }

        return path;
    }
}
