namespace Sharplight.WebGpu;

/// <summary>
/// A range of a WebGPU buffer that holds one buffer of a segment: the whole buffer, or (segment inputs and outputs in the shared memory
/// of <see cref="Sharplight.Runtime.CompileOptions.SegmentIo"/>, #2291) a view at <see cref="Offset"/>.
/// </summary>
/// <param name="Handle">The WebGPU buffer.</param>
/// <param name="Size">Bytes of the range (a multiple of 4).</param>
internal sealed record WebGpuBuffer(nint Handle, ulong Size)
{
    /// <summary>Byte offset of the range in the WebGPU buffer (0 for a whole buffer; a multiple of 4).</summary>
    public ulong Offset { get; init; }

    /// <summary>Bytes of the WebGPU buffer itself, which a launch's binding window may cover beyond the range.</summary>
    public ulong BufferSize { get; init; } = Size;

    /// <summary>The range of <paramref name="size"/> bytes at <paramref name="offset"/> of this one.</summary>
    public WebGpuBuffer View(ulong offset, ulong size) => this with { Offset = Offset + offset, Size = size };
}
