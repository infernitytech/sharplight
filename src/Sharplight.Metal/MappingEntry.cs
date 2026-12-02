namespace Sharplight.Metal;

/// <summary>One wrapped range of a file mapping of a <see cref="MetalDevice"/>: its buffer, its page-aligned bounds and the views using it.</summary>
/// <param name="handle">The retained <c>MTLBuffer</c> over the range's pages.</param>
/// <param name="start">The page-aligned address the buffer starts at.</param>
/// <param name="end">The page-aligned address after the buffer's last byte.</param>
internal sealed class MappingEntry(nint handle, nint start, nint end)
{
    public nint Handle { get; } = handle;

    public nint Start { get; } = start;

    public nint End { get; } = end;

    /// <summary>Weight buffers addressing the range (guarded by the device's mapping lock).</summary>
    public int References { get; set; }
}
