using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Maintenance;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A storage location card: the folder, its volume's total and free space, and what Studio uses in it.</summary>
internal sealed class StorageLocationViewModel
{
    /// <param name="usage">The measured location.</param>
    /// <param name="sameDiskAs">The title of an earlier card on the same volume, which shows the disk's figures; null when this card shows them.</param>
    public StorageLocationViewModel(StorageLocationUsage usage, string? sameDiskAs = null)
    {
        Title = usage.Title;
        Volume = usage.Volume;
        SameDiskAs = sameDiskAs;
        Path = usage.Path;
        UsedBytes = usage.UsedBytes;
        TotalBytes = usage.TotalBytes;
        FreeBytes = usage.FreeBytes;
        Slices = [.. usage.Items.Select(item => new StorageSliceViewModel(item, usage.UsedBytes))];
    }

    /// <summary>The role of the location (<c>Model store</c>).</summary>
    public string Title { get; }

    /// <summary>The folder.</summary>
    public string Path { get; }

    /// <summary>The root of the volume, or null when unknown.</summary>
    public string? Volume { get; }

    /// <summary>The title of the card that shows this volume's figures, or null when this card shows them.</summary>
    public string? SameDiskAs { get; }

    /// <summary>This card shows the disk's free space and fill bar (the first card of its volume).</summary>
    public bool ShowsDisk => SameDiskAs is null;

    /// <summary><c>Same disk as Model store</c>, or empty.</summary>
    public string SameDiskText => SameDiskAs is null ? "" : $"On the same disk as {SameDiskAs}";

    /// <summary>What Studio uses in the folder.</summary>
    public long UsedBytes { get; }

    /// <summary>The volume's size, or 0 when unknown.</summary>
    public long TotalBytes { get; }

    /// <summary>The volume's free space, or 0 when unknown.</summary>
    public long FreeBytes { get; }

    /// <summary>The slices.</summary>
    public IReadOnlyList<StorageSliceViewModel> Slices { get; }

    /// <summary><c>Studio uses 41.2 GB here</c>.</summary>
    public string UsedText => $"Studio uses {ByteFormat.Format(UsedBytes)} here";

    /// <summary><c>Disk: 120 GB free of 500 GB</c>, or a note when the volume is unknown.</summary>
    public string VolumeText => TotalBytes > 0 ? $"Disk: {ByteFormat.Format(FreeBytes)} free of {ByteFormat.Format(TotalBytes)}" : "Disk size unknown";

    /// <summary>How full the volume is, 0..1 (0 when unknown); the bar under <see cref="VolumeText"/>.</summary>
    public double VolumeFullFraction => TotalBytes > 0 ? Math.Clamp(1 - (double)FreeBytes / TotalBytes, 0, 1) : 0;

    /// <summary>The volume has less than 10 % free (the card warns).</summary>
    public bool IsLow => TotalBytes > 0 && (double)FreeBytes / TotalBytes < 0.10;
}
