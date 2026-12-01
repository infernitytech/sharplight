using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>Zero-copy view of a byte range inside a memory-mapped GGUF file; reads fail once the file is disposed.</summary>
internal sealed unsafe class GgufWeightSource(GgufFile file, long offset, long length) : IWeightSource
{
    /// <inheritdoc/>
    public long ByteLength => length;

    /// <inheritdoc/>
    public void Read(long off, Span<byte> destination)
    {
        if (off < 0 || off + destination.Length > length)
        {
            throw new ArgumentOutOfRangeException(nameof(off));
        }

        file.ThrowIfDisposed();
        new ReadOnlySpan<byte>(file.BasePointer + offset + off, destination.Length).CopyTo(destination);
    }

    /// <inheritdoc/>
    public nint TryGetPointer()
    {
        file.ThrowIfDisposed();
        return (nint)(file.BasePointer + offset);
    }

    /// <inheritdoc/>
    public bool TryGetMapping(out nint mappingBase, out long mappingLength)
    {
        file.ThrowIfDisposed();
        mappingBase = file.IsMapped ? (nint)file.BasePointer : 0;
        mappingLength = file.IsMapped ? file.FileLength : 0;
        return file.IsMapped;
    }

    /// <inheritdoc/>
    public bool TryGetFileRange(out string path, out long fileOffset)
    {
        file.ThrowIfDisposed();
        path = file.IsMapped ? file.Path : "";
        fileOffset = file.IsMapped ? offset : 0;
        return file.IsMapped;
    }
}
