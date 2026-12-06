using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Models;
using Sharplight.Storage;
using Sharplight.Tensors;

namespace Sharplight.Import.Safetensors;

/// <summary>
/// A memory-mapped, read-only safetensors file. Only the JSON header is parsed; tensor data is never
/// copied unless requested. Disposing unmaps the file: weights obtained from it must not be read afterwards.
/// </summary>
internal sealed unsafe class SafetensorsFile : IDisposable
{
    private const long MaxHeaderBytes = 256L << 20;
    private const int HeaderLengthBytes = sizeof(ulong);

    private readonly TorchCheckpointFile? _torch;
    private readonly Dictionary<string, SafetensorsTensor> _tensors = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _metadata = new(StringComparer.Ordinal);

    /// <summary>The path the file was opened from.</summary>
    public string Path { get; }

    /// <summary>Absolute file offset of the data section.</summary>
    public long DataOffset { get; }

    /// <summary>The tensors of this file by name.</summary>
    public IReadOnlyDictionary<string, SafetensorsTensor> Tensors => _tensors;

    /// <summary>The <c>__metadata__</c> entries of the header (empty when there are none, and for PyTorch checkpoints).</summary>
    public IReadOnlyDictionary<string, string> Metadata => _metadata;

    /// <summary>The mapping of the whole file (of the PyTorch checkpoint for <see cref="OpenTorch"/>); its pointer throws <see cref="ObjectDisposedException"/> after disposal.</summary>
    internal MappedFile Mapping { get; }

    private SafetensorsFile(string path)
    {
        Path = path;
        long fileLength = MappedFile.LengthOf(path);
        if (fileLength < HeaderLengthBytes)
        {
            throw new InvalidDataException($"{path}: too small to be a safetensors file.");
        }

        Mapping = new MappedFile(path);
        try
        {
            byte* start = Mapping.Pointer;
            ulong headerLength = *(ulong*)start; // little-endian on all supported platforms
            if (headerLength > (ulong)MaxHeaderBytes || HeaderLengthBytes + (long)headerLength > fileLength)
            {
                throw new InvalidDataException($"{path}: invalid safetensors header length {headerLength}.");
            }

            DataOffset = HeaderLengthBytes + (long)headerLength;
            long dataLength = fileLength - DataOffset;

            var header = new ReadOnlySpan<byte>(start + HeaderLengthBytes, (int)headerLength).ToArray();
            using var doc = JsonDocument.Parse(header);
            foreach (var property in doc.RootElement.EnumerateObject())
            {
                if (property.Name != "__metadata__")
                {
                    _tensors[property.Name] = ParseTensor(property, dataLength);
                }
                else if (property.Value.ValueKind == JsonValueKind.Object)
                {
                    foreach (var entry in property.Value.EnumerateObject().Where(e => e.Value.ValueKind == JsonValueKind.String))
                    {
                        _metadata[entry.Name] = entry.Value.GetString()!;
                    }
                }
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private SafetensorsFile(TorchCheckpointFile torch)
    {
        _torch = torch;
        Path = torch.Path;
        DataOffset = 0;
        Mapping = torch.Mapping;
        foreach (var (name, entry) in torch.Tensors)
        {
            _tensors[name] = new SafetensorsTensor
            {
                Name = name,
                DType = TorchDTypeName(entry.DType),
                Type = entry.DType.ToDataType(),
                Shape = entry.Permutation is { } permutation ? permutation.Select(p => entry.Shape[p]).ToArray() : entry.Shape,
                Offset = entry.FileOffset,
                ByteLength = entry.ByteLength,
                File = this,
                Converted = entry.Permutation is null ? null : Permuted(torch, entry, name),
            };
        }
    }

    /// <summary>
    /// A tensor saved as a permuted view (a transposed weight, <see cref="TorchTensorEntry.Permutation"/>) in its logical row-major order: a
    /// derived weight that reorders the stored bytes on first read (<see cref="TorchCheckpointFile.ReadLogical"/>, #1855).
    /// </summary>
    private static WeightInfo Permuted(TorchCheckpointFile torch, TorchTensorEntry entry, string name)
    {
        var shape = new Shape(entry.Permutation!.Select(p => (Dim)entry.Shape[p]));
        return WeightInfo.Derived(name, entry.DType.ToDataType(), shape, () => torch.ReadLogical(entry));
    }

    /// <summary>
    /// Opens a PyTorch checkpoint (<c>.bin</c> / <c>.pt</c> / <c>.pth</c> / <c>.ckpt</c>) through the restricted unpickler of
    /// <c>Sharplight.Import.PyTorch</c> and presents its tensors like safetensors entries (offsets are absolute file offsets).
    /// Tensors saved as a permuted view (e.g. a transposed <c>nn.Linear</c> weight) are accepted whatever
    /// <see cref="TorchCheckpointOptions.AllowPermuted"/> says: their entry has the logical shape and a <see cref="SafetensorsTensor.Converted"/>
    /// weight that reorders the stored bytes on first read, while <see cref="SafetensorsTensor.Pointer"/> / <see cref="SafetensorsTensor.Source"/>
    /// still address the storage order.
    /// </summary>
    /// <param name="path">The checkpoint file.</param>
    /// <param name="options">Unpickler settings, or <see langword="null"/> for the defaults.</param>
    /// <returns>The opened file.</returns>
    /// <exception cref="UnsafePickleException">The pickle uses an opcode or global outside the tensor state-dict subset.</exception>
    public static SafetensorsFile OpenTorch(string path, TorchCheckpointOptions? options = null)
        => new(TorchCheckpointFile.Open(path, TorchCheckpointOptions.With(options, allowPermuted: true)));

    /// <summary>Opens a safetensors file, or any other file as a PyTorch checkpoint (<see cref="OpenTorch"/>), by its extension (<see cref="CheckpointFiles.IsSafetensors"/>).</summary>
    /// <param name="path">The checkpoint file.</param>
    /// <param name="torch">Unpickler settings for a PyTorch file, or <see langword="null"/> for the defaults.</param>
    /// <returns>The opened file.</returns>
    public static SafetensorsFile OpenAny(string path, TorchCheckpointOptions? torch = null) => CheckpointFiles.IsSafetensors(path) ? Open(path) : OpenTorch(path, torch);

    private static string TorchDTypeName(TorchDType dtype) => dtype switch
    {
        TorchDType.Float64 => "F64",
        TorchDType.Float32 => "F32",
        TorchDType.Float16 => "F16",
        TorchDType.BFloat16 => "BF16",
        TorchDType.Int64 => "I64",
        TorchDType.Int32 => "I32",
        TorchDType.Int16 => "I16",
        TorchDType.Int8 => "I8",
        TorchDType.UInt8 => "U8",
        _ => "BOOL",
    };

    /// <summary>Opens and memory-maps <paramref name="path"/> and parses its header.</summary>
    /// <exception cref="InvalidDataException">The header is malformed or a tensor lies outside the data section.</exception>
    public static SafetensorsFile Open(string path) => new(path);

    private SafetensorsTensor ParseTensor(JsonProperty property, long dataLength)
    {
        string name = property.Name;
        var entry = property.Value;
        string dtype = entry.GetProperty("dtype").GetString() ?? throw new InvalidDataException($"{Path}: tensor '{name}' has no dtype.");
        var shape = entry.GetProperty("shape").EnumerateArray().Select(x => x.GetInt64()).ToArray();
        var offsets = entry.GetProperty("data_offsets");
        long begin = offsets[0].GetInt64();
        long end = offsets[1].GetInt64();
        if (begin < 0 || end < begin || end > dataLength)
        {
            throw new InvalidDataException($"{Path}: tensor '{name}' data offsets [{begin},{end}) are outside the data section ({dataLength} bytes).");
        }

        int elementBytes = SafetensorsTensor.ElementBytes(dtype);
        long elements = 1;
        foreach (var dim in shape)
        {
            elements = checked(elements * dim);
        }

        if (elementBytes != 0 && elements * elementBytes != end - begin)
        {
            throw new InvalidDataException($"{Path}: tensor '{name}' ({dtype} {string.Join('x', shape)}) has {end - begin} bytes, expected {elements * elementBytes}.");
        }

        return new SafetensorsTensor
        {
            Name = name,
            DType = dtype,
            Type = SafetensorsTensor.MapDType(dtype),
            Shape = shape,
            Offset = begin,
            ByteLength = end - begin,
            File = this,
        };
    }

    /// <summary>Unmaps the file. Safe to call more than once.</summary>
    public void Dispose()
    {
        if (_torch != null)
        {
            _torch.Dispose();
            return;
        }

        Mapping.Dispose();
    }
}
