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

    /// <summary>
    /// Pieces smaller than this on average count as fragmented. On the Mac mini's SSD (cold reads of 8 MiB with 1-8 readers, #1053) files of
    /// 1 MiB pieces read at 3.1 GB/s like contiguous ones, 128-256 KiB pieces at 1.8-2.2 GB/s, 64 KiB at 1.2-2.0, 16-32 KiB at 1.1-1.3 and
    /// 8 KiB at 0.8-1.2 GB/s. A user saw a GGUF of 0.7 MiB pieces load at 3.6-4.4 GB/s on an M1 Pro with a 1 MiB limit warning on every load.
    /// </summary>
    public const long MinAverageExtentBytes = 128L << 10;

    /// <summary>
    /// A volume with less than this share of its capacity free counts as nearly full: APFS then hands out small extents, so a copy made there
    /// is fragmented too (#1053: ~1 MiB extents on a 90 % full disk, with or without <c>F_PREALLOCATE</c>; #932: 8 KiB with 1.9 GB free).
    /// </summary>
    public const double NearlyFullFreeShare = 0.15;

    /// <summary>Free bytes of the file's volume when it was measured, or null if unknown.</summary>
    public long? VolumeFreeBytes { get; init; }

    /// <summary>Capacity of the file's volume in bytes, or null if unknown.</summary>
    public long? VolumeTotalBytes { get; init; }

    /// <summary>
    /// Whether the file's volume was nearly full when it was measured: less than <see cref="NearlyFullFreeShare"/> of it free, or not room for
    /// two copies of the file. A copy made then is likely to be fragmented again, so space must be freed first.
    /// </summary>
    public bool IsVolumeNearlyFull => VolumeFreeBytes is { } free
        && ((VolumeTotalBytes is > 0 and var total && free < total * NearlyFullFreeShare) || free < 2 * FileBytes);

    /// <summary>The average piece size over the scanned bytes.</summary>
    public long AverageExtentBytes => Extents > 0 ? ScannedBytes / Extents : ScannedBytes;

    /// <summary>
    /// Whether the file is large (<see cref="MinFileBytes"/>) and its pieces small on average (<see cref="MinAverageExtentBytes"/>) over at least
    /// 64 MiB, so that reading it is bound by the pieces rather than the disk.
    /// </summary>
    public bool IsFragmented => FileBytes >= MinFileBytes && ScannedBytes >= 64L << 20 && AverageExtentBytes < MinAverageExtentBytes;

    /// <summary>The estimated pieces of the whole file at the scanned density.</summary>
    public long EstimatedExtents => ScannedBytes >= FileBytes || ScannedBytes <= 0 ? Extents : (long)((double)Extents * FileBytes / ScannedBytes);

    /// <summary>
    /// The warning shown to users for a fragmented file: what it costs and how to fix it; on a nearly full volume
    /// (<see cref="IsVolumeNearlyFull"/>) freeing space comes first.
    /// </summary>
    public string Describe()
    {
        string size = string.Create(CultureInfo.InvariantCulture, $"{FileBytes / 1e9:F1} GB");
        string pieces = string.Create(CultureInfo.InvariantCulture, $"~{EstimatedExtents:N0} pieces of {AverageExtentBytes / 1024.0:F0} KiB");
        string fix = IsVolumeNearlyFull
            ? string.Create(CultureInfo.InvariantCulture,
                $"Its volume is nearly full ({VolumeFreeBytes / 1e9:F1} GB free), and a copy made now would be fragmented too: free disk space first "
                + $"(at least 15 % of the volume and twice the file), then copy it to a new file: ")
            : "Copying it to a new file on a volume with free space fixes that: ";
        return $"{ModelFileFragmentation.WarningPrefix}: {Path} ({size}) lies in {pieces} on average, so it loads up to a few times slower than "
            + "the disk allows. " + fix
            + (OperatingSystem.IsMacOS()
                ? "`cp model model.new && mv model.new model` (not a Finder duplicate, which shares the pieces)."
                : "`cp --reflink=never model model.new && mv model.new model` (a reflink copy shares the pieces).");
    }
}
