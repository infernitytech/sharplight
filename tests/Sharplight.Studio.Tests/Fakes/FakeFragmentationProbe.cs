using System.Collections.Concurrent;
using Sharplight.Runtime;
using Sharplight.Studio.Services.Maintenance;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A fragmentation check that reports what the test says (a really fragmented file cannot be made on purpose).</summary>
internal sealed class FakeFragmentationProbe : IFragmentationProbe
{
    /// <summary>The fragmented files reported per model path (file or folder); others are healthy.</summary>
    public ConcurrentDictionary<string, IReadOnlyList<FileFragmentation>> Fragmented { get; } = new(StringComparer.Ordinal);

    /// <summary>Paths <see cref="FindFragmented"/> was asked about, in order.</summary>
    public ConcurrentQueue<string> Checked { get; } = new();

    /// <summary>Bytes free on every volume.</summary>
    public long Free { get; set; } = long.MaxValue;

    /// <inheritdoc/>
    public bool IsSupported { get; set; } = true;

    /// <inheritdoc/>
    public IReadOnlyList<FileFragmentation> FindFragmented(string path)
    {
        Checked.Enqueue(path);
        return Fragmented.TryGetValue(path, out var files) ? files : [];
    }

    /// <inheritdoc/>
    public FileFragmentation? Measure(string file)
    {
        long length = new FileInfo(file).Length;
        return new FileFragmentation(file, length, length, 3);
    }

    /// <inheritdoc/>
    public long FreeBytes(string folder) => Free;

    /// <summary>A report of <paramref name="file"/> as 8 KiB pieces, claiming it is 4 GB (so it counts as fragmented whatever its real size).</summary>
    public static FileFragmentation Pieces(string file) => new(file, 4L << 30, 1L << 30, (1L << 30) / 8192);
}
