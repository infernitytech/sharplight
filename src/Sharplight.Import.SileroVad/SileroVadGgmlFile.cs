using System.Buffers.Binary;
using System.Text;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.SileroVad;

/// <summary>
/// whisper.cpp's Silero VAD file (<c>ggml-silero-v*.bin</c>, written by whisper.cpp's <c>models/convert-silero-vad-to-ggml.py</c>; #2873): the legacy ggml
/// magic, the model type <c>silero-16k</c>, the silero-vad version, the frame and context sizes, the layer sizes, then the tensors (dimension count, name
/// length, ggml type, ggml dimensions innermost first, name, data) to the end of the file. The converter squeezes unit dimensions away and stores the
/// convolutions and the STFT basis as f16. The file is small (under 1 MB), so it is read whole.
/// </summary>
internal sealed class SileroVadGgmlFile
{
    private const uint Magic = 0x67676d6c;
    private const string ModelType = "silero-16k";

    private SileroVadGgmlFile(string path)
    {
        byte[] data = File.ReadAllBytes(path);
        int position = 0;
        if (UInt(data, ref position) != Magic || Text(data, ref position) != ModelType)
        {
            throw new InvalidDataException($"{path}: not a whisper.cpp Silero VAD file (no ggml magic and '{ModelType}').");
        }

        Version = $"{Int(data, ref position)}.{Int(data, ref position)}.{Int(data, ref position)}";
        FrameSamples = Int(data, ref position);
        ContextSamples = Int(data, ref position);
        int encoders = Int(data, ref position);
        // Per encoder layer: in channels, out channels, kernel size; then the LSTM's input and hidden sizes and the head's in and out channels.
        position += checked(((encoders * 3) + 4) * sizeof(int));
        var tensors = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        while (position < data.Length)
        {
            int dimensions = Int(data, ref position);
            int nameLength = Int(data, ref position);
            int typeId = Int(data, ref position);
            if (dimensions is < 0 or > 4 || nameLength is < 1 or > 1024)
            {
                throw new InvalidDataException($"{path}: implausible tensor header at offset {position} (dimensions {dimensions}, name length {nameLength}).");
            }

            var dims = new long[dimensions];
            for (int i = 0; i < dimensions; i++)
            {
                // ggml lists the innermost dimension first; Sharplight shapes are row-major.
                dims[dimensions - 1 - i] = Int(data, ref position);
            }

            string name = Encoding.UTF8.GetString(Bytes(data, ref position, nameLength));
            var type = typeId switch
            {
                0 => DataType.F32,
                1 => DataType.F16,
                _ => throw new NotSupportedException($"{path}: tensor '{name}' has ggml type {typeId}; only f32 and f16 are supported."),
            };
            var shape = dimensions == 0 ? new Shape(1) : new Shape(dims.Select(d => (Dim)d));
            byte[] bytes = Bytes(data, ref position, checked((int)type.ByteSize(shape.Elements()))).ToArray();
            tensors[name] = new WeightInfo { Name = name, Type = type, Shape = shape, Source = new MemoryWeightSource(bytes) };
        }

        Tensors = tensors;
    }

    /// <summary>The silero-vad version the file was converted from (e.g. <c>6.2.0</c>).</summary>
    public string Version { get; }

    /// <summary>The samples of one frame.</summary>
    public int FrameSamples { get; }

    /// <summary>The context samples before a frame.</summary>
    public int ContextSamples { get; }

    /// <summary>The tensors by their stored name (<c>_model.encoder.0.reparam_conv.weight</c>, ...).</summary>
    public IReadOnlyDictionary<string, WeightInfo> Tensors { get; }

    /// <summary>Reads a file.</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="InvalidDataException">The file is not a well-formed whisper.cpp Silero VAD file.</exception>
    public static SileroVadGgmlFile Open(string path) => new(path);

    /// <summary>Whether <paramref name="path"/> is a file that starts like a whisper.cpp Silero VAD file.</summary>
    /// <param name="path">A path.</param>
    public static bool HasHeader(string path)
    {
        if (!File.Exists(path))
        {
            return false;
        }

        try
        {
            using var stream = File.OpenRead(path);
            Span<byte> head = stackalloc byte[8 + ModelType.Length];
            return stream.ReadAtLeast(head, head.Length, throwOnEndOfStream: false) == head.Length && BinaryPrimitives.ReadUInt32LittleEndian(head) == Magic
                && BinaryPrimitives.ReadInt32LittleEndian(head[4..]) == ModelType.Length && head[8..].SequenceEqual(Encoding.ASCII.GetBytes(ModelType));
        }
        catch (IOException)
        {
            return false;
        }
    }

    private static ReadOnlySpan<byte> Bytes(byte[] data, ref int position, int count)
    {
        if (count < 0 || position + count > data.Length)
        {
            throw new InvalidDataException($"Truncated Silero VAD file: {count} bytes at offset {position} exceed the file length {data.Length}.");
        }

        var span = data.AsSpan(position, count);
        position += count;
        return span;
    }

    private static int Int(byte[] data, ref int position) => BinaryPrimitives.ReadInt32LittleEndian(Bytes(data, ref position, sizeof(int)));

    private static uint UInt(byte[] data, ref int position) => BinaryPrimitives.ReadUInt32LittleEndian(Bytes(data, ref position, sizeof(uint)));

    private static string Text(byte[] data, ref int position)
    {
        int length = Int(data, ref position);
        return length is < 0 or > 64 ? "" : Encoding.UTF8.GetString(Bytes(data, ref position, length));
    }
}
