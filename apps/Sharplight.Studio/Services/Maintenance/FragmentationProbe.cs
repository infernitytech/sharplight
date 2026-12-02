using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Maintenance;

/// <summary><see cref="IFragmentationProbe"/> over <see cref="ModelFileFragmentation"/> and the volume's free space.</summary>
internal sealed class FragmentationProbe : IFragmentationProbe
{
    /// <inheritdoc/>
    public bool IsSupported => ModelFileFragmentation.IsSupported;

    /// <inheritdoc/>
    public IReadOnlyList<FileFragmentation> FindFragmented(string path) => ModelFileFragmentation.FindFragmented(path);

    /// <inheritdoc/>
    public FileFragmentation? Measure(string file) => ModelFileFragmentation.Measure(file);

    /// <inheritdoc/>
    public long FreeBytes(string folder) => new DriveInfo(folder).AvailableFreeSpace;
}
