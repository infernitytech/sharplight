namespace Sharplight.Models;

/// <summary>
/// An <see cref="IWeightSource"/> over a byte range of a file that is read on demand (opened per read, so nothing stays open and the file may be
/// deleted or replaced between reads): large data a client reads piecewise, such as a saved voice's caches (<see cref="Speech.VoiceLibrary"/>).
/// </summary>
internal sealed class FileRangeWeightSource : IWeightSource
{
    private readonly string _path;
    private readonly long _offset;

    /// <summary>Creates the source.</summary>
    /// <param name="path">The file.</param>
    /// <param name="offset">The range's first byte in the file.</param>
    /// <param name="length">The range's length in bytes.</param>
    public FileRangeWeightSource(string path, long offset, long length)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        _path = path;
        _offset = offset;
        ByteLength = length;
    }

    /// <inheritdoc/>
    public long ByteLength { get; }

    /// <inheritdoc/>
    public void Read(long offset, Span<byte> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(offset + destination.Length, ByteLength, nameof(destination));
        using var handle = File.OpenHandle(_path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        int done = 0;
        while (done < destination.Length)
        {
            int read = RandomAccess.Read(handle, destination[done..], _offset + offset + done);
            if (read == 0)
            {
                throw new EndOfStreamException($"{_path} ends before byte {_offset + offset + done}.");
            }

            done += read;
        }
    }

    /// <inheritdoc/>
    public bool TryGetFileRange(out string path, out long offset)
    {
        path = _path;
        offset = _offset;
        return true;
    }
}
