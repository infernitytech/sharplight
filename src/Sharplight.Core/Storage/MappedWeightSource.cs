using Sharplight.Models;

namespace Sharplight.Storage;

/// <summary>
/// A byte range of a <see cref="MappedFile"/> as a zero-copy weight source; reads fail once the file is disposed. The one mapped-range source
/// of the importers (#1532): safetensors and PyTorch tensors, ONNX external data.
/// </summary>
/// <param name="file">The open file.</param>
/// <param name="fileOffset">Offset of the first byte in the file.</param>
/// <param name="length">Size of the range in bytes.</param>
/// <param name="exposeFile">
/// Whether <see cref="TryGetMapping"/> and <see cref="TryGetFileRange"/> report the mapping and the file range (safetensors views), so that
/// providers can map the whole file once and experts can be read from disk; otherwise only the pointer is exposed.
/// </param>
internal sealed unsafe class MappedWeightSource(MappedFile file, long fileOffset, long length, bool exposeFile = false) : IWeightSource
{
    /// <inheritdoc/>
    public long ByteLength => length;

    /// <inheritdoc/>
    public void Read(long offset, Span<byte> destination)
    {
        if (offset < 0 || offset + destination.Length > length)
        {
            throw new ArgumentOutOfRangeException(nameof(offset));
        }

        new ReadOnlySpan<byte>(file.Pointer + fileOffset + offset, destination.Length).CopyTo(destination);
    }

    /// <inheritdoc/>
    public nint TryGetPointer() => (nint)(file.Pointer + fileOffset);

    /// <inheritdoc/>
    public bool TryGetMapping(out nint mappingBase, out long mappingLength)
    {
        if (!exposeFile)
        {
            mappingBase = 0;
            mappingLength = 0;
            return false;
        }

        mappingBase = (nint)file.Pointer;
        mappingLength = file.Length;
        return true;
    }

    /// <inheritdoc/>
    public bool TryGetFileRange(out string path, out long offset)
    {
        if (!exposeFile)
        {
            path = "";
            offset = 0;
            return false;
        }

        path = file.Path;
        offset = fileOffset;
        return File.Exists(path);
    }
}
