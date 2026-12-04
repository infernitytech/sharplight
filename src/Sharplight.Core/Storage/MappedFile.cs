using System.IO.MemoryMappedFiles;

namespace Sharplight.Storage;

/// <summary>
/// A whole file memory-mapped read-only, whose address stays valid until disposed. The one mmap wrapper of the importers (#1532):
/// safetensors, PyTorch, GGUF, ONNX external data and whisper.cpp files compose it instead of mapping files themselves.
/// </summary>
internal sealed unsafe class MappedFile : IDisposable
{
    private MemoryMappedFile? _mmf;
    private MemoryMappedViewAccessor? _view;
    private byte* _base;

    /// <summary>Maps <paramref name="path"/>.</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="InvalidDataException">The file is empty (an empty file cannot be mapped).</exception>
    public MappedFile(string path)
    {
        Path = path;
        Length = LengthOf(path);
        if (Length == 0)
        {
            throw new InvalidDataException($"{path} is empty.");
        }

        _mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        try
        {
            _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* pointer = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            _base = pointer + _view.PointerOffset;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The path the file was opened from.</summary>
    public string Path { get; }

    /// <summary>Bytes in the mapping (the whole file).</summary>
    public long Length { get; }

    /// <summary>Whether <see cref="Dispose"/> ran.</summary>
    public bool IsDisposed => _base == null;

    /// <summary>The first byte of the mapping.</summary>
    /// <exception cref="ObjectDisposedException">The file is disposed.</exception>
    public byte* Pointer
    {
        get
        {
            ObjectDisposedException.ThrowIf(_base == null, this);
            return _base;
        }
    }

    /// <summary>The bytes <paramref name="offset"/> to <paramref name="offset"/> + <paramref name="length"/> (to the end of the file for a negative length).</summary>
    /// <param name="offset">The first byte.</param>
    /// <param name="length">The number of bytes, at most <see cref="int.MaxValue"/>.</param>
    /// <exception cref="ObjectDisposedException">The file is disposed.</exception>
    public ReadOnlySpan<byte> AsSpan(long offset = 0, long length = -1)
    {
        if (length < 0)
        {
            length = Length - offset;
        }

        return new ReadOnlySpan<byte>(Pointer + offset, checked((int)length));
    }

    /// <summary>Unmaps the file. Safe to call more than once.</summary>
    public void Dispose()
    {
        if (_base != null)
        {
            _view!.SafeMemoryMappedViewHandle.ReleasePointer();
            _base = null;
        }

        _view?.Dispose();
        _view = null;
        _mmf?.Dispose();
        _mmf = null;
    }

    /// <summary>The size of the file <paramref name="path"/> names, following symbolic links (<see cref="FileInfo.Length"/> reports the link's own size).</summary>
    /// <param name="path">The file.</param>
    public static long LengthOf(string path)
    {
        using var handle = File.OpenHandle(path);
        return RandomAccess.GetLength(handle);
    }
}
