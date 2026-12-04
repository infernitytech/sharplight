using Sharplight.Tensors;

namespace Sharplight.Import.PyTorch;

/// <summary>Element type of a tensor stored in a PyTorch checkpoint.</summary>
internal enum TorchDType
{
    /// <summary>64-bit float (<c>torch.DoubleStorage</c>).</summary>
    Float64,

    /// <summary>32-bit float (<c>torch.FloatStorage</c>).</summary>
    Float32,

    /// <summary>16-bit IEEE float (<c>torch.HalfStorage</c>).</summary>
    Float16,

    /// <summary>bfloat16 (<c>torch.BFloat16Storage</c>).</summary>
    BFloat16,

    /// <summary>64-bit signed integer (<c>torch.LongStorage</c>).</summary>
    Int64,

    /// <summary>32-bit signed integer (<c>torch.IntStorage</c>).</summary>
    Int32,

    /// <summary>16-bit signed integer (<c>torch.ShortStorage</c>).</summary>
    Int16,

    /// <summary>8-bit signed integer (<c>torch.CharStorage</c>).</summary>
    Int8,

    /// <summary>8-bit unsigned integer (<c>torch.ByteStorage</c>).</summary>
    UInt8,

    /// <summary>Boolean, one byte per element (<c>torch.BoolStorage</c>).</summary>
    Bool,
}

/// <summary>Helpers for <see cref="TorchDType"/>.</summary>
internal static class TorchDTypeExtensions
{
    extension(TorchDType dtype)
    {
        /// <summary>Size of one element in bytes.</summary>
        public int ElementSize => dtype switch
        {
            TorchDType.Float64 or TorchDType.Int64 => 8,
            TorchDType.Float32 or TorchDType.Int32 => 4,
            TorchDType.Float16 or TorchDType.BFloat16 or TorchDType.Int16 => 2,
            _ => 1,
        };

        /// <summary>The Sharplight type of the elements (every PyTorch storage type has one).</summary>
        public DataType ToDataType() => dtype switch
        {
            TorchDType.Float64 => DataType.F64,
            TorchDType.Float32 => DataType.F32,
            TorchDType.Float16 => DataType.F16,
            TorchDType.BFloat16 => DataType.BF16,
            TorchDType.Int64 => DataType.I64,
            TorchDType.Int32 => DataType.I32,
            TorchDType.Int16 => DataType.I16,
            TorchDType.Int8 => DataType.I8,
            TorchDType.UInt8 => DataType.U8,
            TorchDType.Bool => DataType.Bool,
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, null),
        };
    }
}
