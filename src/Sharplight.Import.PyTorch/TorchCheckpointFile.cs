using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Storage;
using Sharplight.Tensors;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// A memory-mapped PyTorch checkpoint (<c>.bin</c>, <c>.pt</c>, <c>.pth</c>, <c>.ckpt</c>; zip or legacy format). Opening parses only
/// the pickle, with a restricted unpickler that never executes code (see <see cref="UnsafePickleException"/>); tensor bytes stay in the
/// map and are addressed by <see cref="TorchTensorEntry.FileOffset"/>. Disposing unmaps the file.
/// </summary>
internal sealed unsafe class TorchCheckpointFile : IDisposable
{
    private TorchCheckpointFile(string path, TorchCheckpointOptions options)
    {
        Path = path;
        Mapping = new MappedFile(path);
        try
        {
            var integers = new Dictionary<string, long>(StringComparer.Ordinal);
            Tensors = TorchCheckpointReader.Read(new FileView(Mapping.Pointer, Length), options, integers);
            Integers = integers;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The path the file was opened from.</summary>
    public string Path { get; }

    /// <summary>Size of the file in bytes.</summary>
    public long Length => Mapping.Length;

    /// <summary>The file mapping the tensors are addressed in.</summary>
    internal MappedFile Mapping { get; }

    /// <summary>The tensors by state-dict key, in file order.</summary>
    public IReadOnlyDictionary<string, TorchTensorEntry> Tensors { get; } = new Dictionary<string, TorchTensorEntry>();

    /// <summary>
    /// The integers stored beside the tensors in the checkpoint's (nested) dictionaries, by the same dotted keys (e.g. Qwen2.5-Omni's <c>spk_dict.pt</c>
    /// <c>Chelsie.bos_token</c>); booleans are not included.
    /// </summary>
    public IReadOnlyDictionary<string, long> Integers { get; } = new Dictionary<string, long>();

    /// <summary>The start of the file mapping; throws <see cref="ObjectDisposedException"/> after disposal.</summary>
    internal byte* BasePointer => Mapping.Pointer;

    /// <summary>A zero-copy view of <paramref name="entry"/>'s stored bytes (storage order for a permuted tensor); reads fail once the file is disposed.</summary>
    /// <param name="entry">One of <see cref="Tensors"/>.</param>
    public IWeightSource Source(TorchTensorEntry entry) => new MappedWeightSource(Mapping, entry.FileOffset, entry.ByteLength);

    /// <summary>
    /// A copy of <paramref name="entry"/>'s bytes in row-major logical order: a tensor saved as a permuted view (<see cref="TorchTensorEntry.Permutation"/>)
    /// is reordered with <see cref="TorchPermutation.ToLogical{T}"/>, a contiguous one is copied as stored.
    /// </summary>
    /// <param name="entry">One of <see cref="Tensors"/>.</param>
    internal byte[] ReadLogical(TorchTensorEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        var bytes = new byte[entry.ByteLength];
        Source(entry).Read(0, bytes);
        if (entry.Permutation is not { } permutation)
        {
            return bytes;
        }

        return entry.DType.ElementSize switch
        {
            8 => Logical<long>(bytes, entry.Shape, permutation),
            4 => Logical<int>(bytes, entry.Shape, permutation),
            2 => Logical<short>(bytes, entry.Shape, permutation),
            _ => TorchPermutation.ToLogical<byte>(bytes, entry.Shape, permutation),
        };

        static byte[] Logical<T>(byte[] storage, long[] shape, int[] permutation)
            where T : unmanaged
            => MemoryMarshal.AsBytes(TorchPermutation.ToLogical(MemoryMarshal.Cast<byte, T>(storage), shape, permutation).AsSpan()).ToArray();
    }

    /// <summary>A zero-copy weight view of <paramref name="entry"/> in its stored type and shape.</summary>
    /// <param name="entry">One of <see cref="Tensors"/>.</param>
    /// <param name="name">The weight name.</param>
    public WeightInfo ToWeightInfo(TorchTensorEntry entry, string name) => new()
    {
        Name = name,
        Type = entry.DType.ToDataType(),
        Shape = new Shape(entry.Shape.Select(d => (Dim)d)),
        Source = Source(entry),
    };

    /// <summary>Maps <paramref name="path"/> and indexes its tensors.</summary>
    /// <param name="path">The checkpoint file.</param>
    /// <param name="options">Reader options; null for a fresh <see cref="TorchCheckpointOptions"/> with the defaults.</param>
    /// <exception cref="UnsafePickleException">The pickle uses an opcode or global outside the tensor state-dict subset.</exception>
    /// <exception cref="InvalidDataException">The file is malformed.</exception>
    /// <exception cref="NotSupportedException">The file has a non-contiguous tensor, is big-endian, or uses an unsupported legacy layout.</exception>
    public static TorchCheckpointFile Open(string path, TorchCheckpointOptions? options = null) => new(path, options ?? new TorchCheckpointOptions());

    /// <summary>Unmaps the file. Safe to call more than once.</summary>
    public void Dispose() => Mapping.Dispose();
}
