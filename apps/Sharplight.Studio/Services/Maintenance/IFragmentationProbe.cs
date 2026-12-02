using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Maintenance;

/// <summary>
/// Looks at how model files lie on the disk (#938 / #946): <see cref="ModelFileFragmentation"/> in the app, a fake in tests (a really
/// fragmented file cannot be made on purpose).
/// </summary>
internal interface IFragmentationProbe
{
    /// <summary>Whether extents can be counted on this OS (macOS, Linux); without it nothing is reported or offered.</summary>
    public bool IsSupported { get; }

    /// <summary>The fragmented files of a model file or folder (<see cref="ModelFileFragmentation.FindFragmented"/>); blocks for up to ~250 ms per file.</summary>
    public IReadOnlyList<FileFragmentation> FindFragmented(string path);

    /// <summary>The layout of one file's start (<see cref="ModelFileFragmentation.Measure"/>), or null when it cannot be measured.</summary>
    public FileFragmentation? Measure(string file);

    /// <summary>Bytes free for a new file in <paramref name="folder"/>'s volume.</summary>
    public long FreeBytes(string folder);
}
