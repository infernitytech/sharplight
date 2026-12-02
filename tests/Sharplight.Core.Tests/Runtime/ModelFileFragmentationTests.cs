using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Core.Tests.Runtime;

/// <summary>The fragmented model file check (#938).</summary>
public sealed class ModelFileFragmentationTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("sl-frag-").FullName;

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
    public void ScanStopsAtMaxBytes()
    {
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS only");
        string path = Write("part.bin", 8L << 20);
        var result = ModelFileFragmentation.Measure(path, maxBytes: 1L << 20);
        Assert.NotNull(result);
        Assert.Equal(1L << 20, result.ScannedBytes);
        Assert.Equal(8L << 20, result.EstimatedExtents / result.Extents * (1L << 20));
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

    /// <summary>A file known to be fragmented (on the Mac mini: ~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf, #932).</summary>
    [Fact]
    public void KnownFragmentedFileIsFound()
    {
        string? path = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_FRAGMENTED_FILE");
        Assert.SkipWhen(string.IsNullOrEmpty(path) || !File.Exists(path), "SHARPLIGHT_TEST_FRAGMENTED_FILE names no file");
        Assert.SkipUnless(ModelFileFragmentation.IsSupported, "extents are counted on macOS only");
        var started = System.Diagnostics.Stopwatch.StartNew();
        var found = ModelFileFragmentation.FindFragmented(Path.GetDirectoryName(path)!);
        Assert.InRange(started.Elapsed.TotalSeconds, 0, 2);
        var result = Assert.Single(found, f => f.Path == Path.GetFullPath(path!));
        Assert.True(result.AverageExtentBytes < 64 << 10, result.Describe());
        TestContext.Current.TestOutputHelper?.WriteLine($"{result.Describe()} [{result.ScannedBytes >> 20} MiB scanned, {started.ElapsedMilliseconds} ms]");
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
