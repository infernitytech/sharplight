using System.Globalization;

namespace Sharplight.Runtime;

/// <summary>
/// How a file's start lies on the disk (<see cref="ModelFileFragmentation.Measure"/>): the number of physically contiguous pieces in the bytes
/// that were looked at. A file written while its disk was nearly full can be split into pieces of a few KiB and then reads at a fraction of
/// the disk's speed with any reader (#932: 8 KiB pieces, 0.8 GB/s against 3.1 GB/s for a copy of the same bytes).
/// </summary>
/// <param name="Path">The file.</param>
/// <param name="FileBytes">The file's length.</param>
/// <param name="ScannedBytes">The bytes from the start of the file whose pieces were counted (the scan is bounded in bytes and time).</param>
/// <param name="Extents">Physically contiguous pieces in <paramref name="ScannedBytes"/>; neighbouring extents that continue each other on the
/// disk count as one.</param>
public sealed record FileFragmentation(string Path, long FileBytes, long ScannedBytes, long Extents)
{
    /// <summary>Files smaller than this are never reported: their load time hardly depends on the layout.</summary>
    public const long MinFileBytes = 1L << 30;

    /// <summary>Pieces smaller than this on average count as fragmented (healthy model files have pieces of tens of MB).</summary>
    public const long MinAverageExtentBytes = 1L << 20;

    /// <summary>The average piece size over the scanned bytes.</summary>
    public long AverageExtentBytes => Extents > 0 ? ScannedBytes / Extents : ScannedBytes;

    /// <summary>
    /// Whether the file is large (<see cref="MinFileBytes"/>) and its pieces small on average (<see cref="MinAverageExtentBytes"/>) over at least
    /// 64 MiB, so that reading it is bound by the pieces rather than the disk.
    /// </summary>
    public bool IsFragmented => FileBytes >= MinFileBytes && ScannedBytes >= 64L << 20 && AverageExtentBytes < MinAverageExtentBytes;

    /// <summary>The estimated pieces of the whole file at the scanned density.</summary>
    public long EstimatedExtents => ScannedBytes >= FileBytes || ScannedBytes <= 0 ? Extents : (long)((double)Extents * FileBytes / ScannedBytes);

    /// <summary>The warning shown to users for a fragmented file: what it costs and how to fix it.</summary>
    public string Describe()
    {
        string size = string.Create(CultureInfo.InvariantCulture, $"{FileBytes / 1e9:F1} GB");
        string pieces = string.Create(CultureInfo.InvariantCulture, $"~{EstimatedExtents:N0} pieces of {AverageExtentBytes / 1024.0:F0} KiB");
        return $"{ModelFileFragmentation.WarningPrefix}: {Path} ({size}) lies in {pieces} on average, so it loads several times slower than "
            + "the disk allows. Copying it to a new file on a volume with free space fixes that: "
            + (OperatingSystem.IsMacOS()
                ? "`cp model model.new && mv model.new model` (not a Finder duplicate, which shares the pieces)."
                : "`cp --reflink=never model model.new && mv model.new model` (a reflink copy shares the pieces).");
    }
}
