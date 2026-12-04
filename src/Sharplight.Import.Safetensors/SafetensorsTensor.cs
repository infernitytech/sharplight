using Sharplight.Models;
using Sharplight.Storage;
using Sharplight.Tensors;

namespace Sharplight.Import.Safetensors;

/// <summary>One tensor entry of a safetensors header.</summary>
internal sealed class SafetensorsTensor
{
    /// <summary>The tensor name as stored in the checkpoint (Hugging Face naming).</summary>
    public required string Name { get; init; }

    /// <summary>The safetensors dtype string, e.g. "BF16".</summary>
    public required string DType { get; init; }

    /// <summary>Sharplight type, or null if the dtype has no Sharplight equivalent (reading it throws).</summary>
    public DataType? Type { get; init; }

    /// <summary>Shape, outermost dimension first (same convention as <see cref="Tensors.Shape"/>).</summary>
    public required long[] Shape { get; init; }

    /// <summary>Offset relative to the start of the data section.</summary>
    public required long Offset { get; init; }

    /// <summary>Size of the tensor data in bytes.</summary>
    public required long ByteLength { get; init; }

    /// <summary>The shard this tensor lives in.</summary>
    public required SafetensorsFile File { get; init; }

    /// <summary>
    /// The weight this entry stands for when an import step replaced the stored bytes (an FP8 weight with its scale folded in by the
    /// Hugging Face importer); null for a plain view of the stored data.
    /// </summary>
    public WeightInfo? Converted { get; init; }

    /// <summary>Address of the stored bytes in the shard's memory map (valid while the checkpoint is open).</summary>
    public unsafe byte* Pointer => File.Mapping.Pointer + File.DataOffset + Offset;

    /// <summary>The value of a one-element float tensor (a per-tensor scale), any float dtype.</summary>
    /// <exception cref="InvalidDataException">The tensor has more than one element.</exception>
    public float Scalar()
    {
        var values = WeightValues.ReadFloats(ToWeightInfo());
        return values.Length == 1 ? values[0] : throw new InvalidDataException($"{Name}: expected one value, found {values.Length}.");
    }

    /// <summary>The safetensors dtype of OCP E8M0 scales (an exponent byte biased by 127, no sign or mantissa).</summary>
    public const string E8m0DType = "F8_E8M0";

    /// <summary>The values of a scale tensor in f32: any readable float dtype, or <see cref="E8m0DType"/> (2^(e - 127), 255 is NaN).</summary>
    /// <exception cref="NotSupportedException">The dtype is neither.</exception>
    public float[] DecodeScales() => DType == E8m0DType ? DecodeExponentScales() : WeightValues.ReadFloats(ToWeightInfo());

    /// <summary>
    /// The values of a scale tensor of exponent bytes (<see cref="E8m0DType"/>, or U8 holding the same codes as MXFP8 / MXFP4 checkpoints
    /// store them): 2^(e - 127), 255 is NaN.
    /// </summary>
    public unsafe float[] DecodeExponentScales()
    {
        var values = new float[ByteLength];
        byte* codes = Pointer;
        for (long i = 0; i < values.LongLength; i++)
        {
            values[i] = codes[i] == 0xFF ? float.NaN : MathF.ScaleB(1f, codes[i] - 127);
        }

        return values;
    }

    /// <summary>A zero-copy weight view over the memory map.</summary>
    /// <exception cref="NotSupportedException">The dtype has no Sharplight equivalent.</exception>
    public WeightInfo ToWeightInfo()
    {
        if (Converted is not null)
        {
            return Converted;
        }

        var type = Type ?? throw new NotSupportedException(
            $"{File.Path}: tensor '{Name}' has unsupported safetensors dtype '{DType}'.");
        return new WeightInfo
        {
            Name = Name,
            Type = type,
            Shape = new Shape(Shape.Select(d => (Dim)d)),
            Source = Source(),
        };
    }

    /// <summary>
    /// A zero-copy view of the stored bytes (also for a <see cref="Converted"/> entry) that reports the file mapping and range
    /// (<see cref="IWeightSource.TryGetMapping"/>, <see cref="IWeightSource.TryGetFileRange"/>).
    /// </summary>
    public IWeightSource Source() => new MappedWeightSource(File.Mapping, File.DataOffset + Offset, ByteLength, exposeFile: true);

    /// <summary>Maps a safetensors dtype to a Sharplight type, or null when it is parsed but not readable.</summary>
    public static DataType? MapDType(string dtype) => dtype switch
    {
        "F32" => DataType.F32,
        "F16" => DataType.F16,
        "BF16" => DataType.BF16,
        "F64" => DataType.F64,
        "I8" => DataType.I8,
        "U8" => DataType.U8,
        "I16" => DataType.I16,
        "I32" => DataType.I32,
        "U32" => DataType.U32,
        "I64" => DataType.I64,
        "BOOL" => DataType.Bool,
        "F8_E4M3" => DataType.F8E4M3,
        "F8_E5M2" => DataType.F8E5M2,
        _ => null, // F8_E8M0, U16, U64, F4, ... : parsed but not readable
    };

    /// <summary>Bytes per element of a safetensors dtype, or 0 for unknown / sub-byte types (their size is not validated).</summary>
    public static int ElementBytes(string dtype) => dtype switch
    {
        "F64" or "I64" or "U64" => 8,
        "F32" or "I32" or "U32" => 4,
        "F16" or "BF16" or "I16" or "U16" => 2,
        "I8" or "U8" or "BOOL" or "F8_E4M3" or "F8_E5M2" or "F8_E8M0" => 1,
        _ => 0,
    };
}
