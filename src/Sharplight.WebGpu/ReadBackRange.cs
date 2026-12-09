namespace Sharplight.WebGpu;

/// <summary>
/// A range of a WebGPU buffer a caller read after a segment's execution (#2475), copied into the segment's read-back buffer at the end of
/// the next execution while it is read after each one.
/// </summary>
/// <param name="handle">The WebGPU buffer.</param>
/// <param name="start">Byte offset of the range in it (a multiple of 4).</param>
internal sealed class ReadBackRange(nint handle, ulong start)
{
    /// <summary>The WebGPU buffer.</summary>
    public nint Handle { get; } = handle;

    /// <summary>Byte offset of the range in it (a multiple of 4).</summary>
    public ulong Start { get; } = start;

    /// <summary>Bytes read last time (a multiple of 4): what the next execution copies.</summary>
    public ulong Length { get; set; }

    /// <summary>Bytes the last execution copied (0 before the first copy).</summary>
    public ulong Copied { get; set; }

    /// <summary>Byte offset of the copy in the read-back buffer (a multiple of 256).</summary>
    public ulong StagingOffset { get; set; }

    /// <summary>Whether the range was read since the last execution (a range not read is no longer copied).</summary>
    public bool Read { get; set; }
}
