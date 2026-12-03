namespace Sharplight.Metal;

/// <summary>The <c>gpuarchiver-*</c> entries of Metal's work folder at a modification time (<see cref="GpuArchiverWorkDirectories"/>).</summary>
internal sealed record FolderListing(DateTime Modified, HashSet<string> Names);
