using System.Buffers.Binary;
using Sharplight.Tensors;

namespace Sharplight.Models;

/// <summary>
/// Reusable weight transforms for importers and architecture mappings (shared by every importer, #1528). Anything that does not change bytes is a
/// zero-copy view (<see cref="WeightInfo.As"/>); everything else is lazily computed through
/// <see cref="WeightInfo.Derived"/> and only runs when the weight is first read.
/// </summary>
internal static class WeightTransforms
{
    /// <summary>Zero-copy rename. 1-D tensors that are not F32 are widened to F32 (llama.cpp keeps all 1-D tensors in F32).</summary>
    public static WeightInfo Plain(WeightInfo src, string name)
        => src.Shape.Rank <= 1 && src.Type != DataType.F32 ? WeightValues.ToF32(src, name) : src.As(name);

    /// <summary>
    /// The weight in a storage type whose elements can be moved individually: block-quantized weights (FP8 blocks) are decoded to
    /// BF16 on first read, element types are returned as they are. For transforms that move single values across blocks
    /// (transposes, column permutations that do not align with the blocks).
    /// </summary>
    public static WeightInfo Elementwise(WeightInfo w)
    {
        if (w.Type.BlockSize == 1 && !Fp8Codec.IsFp8(w.Type))
        {
            return w;
        }

        return WeightInfo.Derived(w.Name, DataType.BF16, w.Shape, () =>
        {
            var values = WeightValues.ReadFloats(w);
            var bytes = new byte[values.LongLength * 2];
            for (long i = 0; i < values.LongLength; i++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(checked((int)(i * 2))), Fp8Codec.ToBFloat16(values[i]));
            }

            return bytes;
        });
    }

    /// <summary>
    /// RMSNorm weights: HF's Qwen3-Next family computes <c>x * (1 + w)</c>; the canonical form folds the
    /// 1 into the stored weight (llama.cpp: <c>data + 1</c> after converting to f32). Result is F32.
    /// </summary>
    public static WeightInfo NormPlusOne(WeightInfo src, string name) => WeightValues.ToF32(src, name, map: static v => v + 1f);

    /// <summary>
    /// Reorders V heads from grouped-by-K-head order to tiled order (llama.cpp <c>_reorder_v_heads</c>):
    /// the axis is viewed as <c>[numK, vPerK, headDim]</c> and permuted to <c>[vPerK, numK, headDim]</c>.
    /// </summary>
    /// <param name="data">The tensor bytes, row-major.</param>
    /// <param name="elemBytes">Bytes per element.</param>
    /// <param name="outerElems">Product of dimensions before the reordered axis.</param>
    /// <param name="numK">Number of key heads.</param>
    /// <param name="vPerK">Value heads per key head.</param>
    /// <param name="innerElems">Product of dimensions after the reordered axis, times headDim.</param>
    public static byte[] ReorderVHeads(byte[] data, int elemBytes, long outerElems, int numK, int vPerK, long innerElems)
    {
        long block = innerElems * elemBytes;
        long axisBytes = block * numK * vPerK;
        if (data.LongLength != outerElems * axisBytes)
        {
            throw new ArgumentException($"Reorder: {data.LongLength} bytes, expected {outerElems * axisBytes}.");
        }

        var dst = new byte[data.Length];
        for (long o = 0; o < outerElems; o++)
        {
            for (int k = 0; k < numK; k++)
            {
                for (int v = 0; v < vPerK; v++)
                {
                    Buffer.BlockCopy(data, checked((int)(o * axisBytes + (k * vPerK + v) * block)),
                                     dst, checked((int)(o * axisBytes + (v * numK + k) * block)), checked((int)block));
                }
            }
        }

        return dst;
    }
}
