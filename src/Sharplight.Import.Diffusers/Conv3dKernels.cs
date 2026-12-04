using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Diffusers;

/// <summary>
/// 3-D convolution kernels of video VAEs in the layout of the frames-as-batch graphs: the kernel's time taps folded into its input
/// channels, so a 3-D convolution over a window of frames is one 2-D convolution over the frames stacked along the channels.
/// </summary>
internal static class Conv3dKernels
{
    /// <summary>
    /// A 3-D convolution kernel [O, C, kt, kh, kw] as the 2-D kernel [O, kt·C, kh, kw] of the stacked frame windows (time-tap-major input
    /// channels); quantized kernels are decoded to f32 first.
    /// </summary>
    public static WeightInfo FoldTimeTaps(string name, WeightInfo stored)
    {
        long outputs = stored.Shape[0].Fixed;
        long channels = stored.Shape[1].Fixed;
        long taps = stored.Shape[2].Fixed;
        long kh = stored.Shape[3].Fixed;
        long kw = stored.Shape[4].Fixed;
        var shape = new Shape(outputs, taps * channels, kh, kw);
        if (taps == 1)
        {
            return stored.As(name, shape);
        }

        var type = stored.Type.IsQuantized ? DataType.F32 : stored.Type;
        return WeightInfo.Derived(name, type, shape, () =>
        {
            if (stored.Type.IsQuantized)
            {
                return FoldTaps(WeightValues.ToBytes(WeightValues.ReadFloats(stored)), type, outputs, channels, taps, kh * kw);
            }

            using var pooled = stored.ReadPooled();
            return FoldTaps(pooled.Span, type, outputs, channels, taps, kh * kw);
        });
    }

    private static byte[] FoldTaps(ReadOnlySpan<byte> source, DataType type, long outputs, long channels, long taps, long elements)
    {
        int block = (int)type.ByteSize(elements);
        var folded = new byte[source.Length];
        for (long o = 0; o < outputs; o++)
        {
            for (long c = 0; c < channels; c++)
            {
                for (long t = 0; t < taps; t++)
                {
                    long from = ((o * channels + c) * taps + t) * block;
                    long to = ((o * taps + t) * channels + c) * block;
                    source.Slice(checked((int)from), block).CopyTo(folded.AsSpan(checked((int)to), block));
                }
            }
        }

        return folded;
    }

    /// <summary>
    /// A causal 3-D convolution kernel [O, C, kt, kh, kw] as the 2-D kernel [O, C, kh, kw] it is on a single frame whose kt − 1 padding
    /// frames repeat it (pad mode "first"): the time taps summed, in f32.
    /// </summary>
    public static WeightInfo SumTimeTaps(string name, WeightInfo stored)
    {
        long outputs = stored.Shape[0].Fixed;
        long channels = stored.Shape[1].Fixed;
        long taps = stored.Shape[2].Fixed;
        long kh = stored.Shape[3].Fixed;
        long kw = stored.Shape[4].Fixed;
        var shape = new Shape(outputs, channels, kh, kw);
        if (taps == 1)
        {
            return stored.As(name, shape);
        }

        return WeightInfo.Derived(name, DataType.F32, shape, () =>
        {
            float[] source = WeightValues.ReadFloats(stored);
            long block = kh * kw;
            var summed = new float[outputs * channels * block];
            for (long oc = 0; oc < outputs * channels; oc++)
            {
                for (long t = 0; t < taps; t++)
                {
                    for (long i = 0; i < block; i++)
                    {
                        summed[oc * block + i] += source[(oc * taps + t) * block + i];
                    }
                }
            }

            var bytes = new byte[summed.Length * sizeof(float)];
            Buffer.BlockCopy(summed, 0, bytes, 0, bytes.Length);
            return bytes;
        });
    }
}
