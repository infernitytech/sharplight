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
            BFloat16.Encode(values, bytes);
            return bytes;
        });
    }

    /// <summary>
    /// The transpose of a 2-D weight <c>[rows, columns]</c> as <c>[columns, rows]</c>, produced on first read (the one lazy transpose of
    /// importers and adapters, #1536). Element types (block size 1, FP8 included) keep their type and move as bytes; a block-quantized
    /// matrix, whose blocks run along the rows, is decoded and transposed as <paramref name="decodedAs"/> (F32 or BF16). Callers that want
    /// FP8 widened first pass <see cref="Elementwise"/>'s result.
    /// </summary>
    /// <param name="w">A rank-2 weight.</param>
    /// <param name="name">The name of the result.</param>
    /// <param name="decodedAs">The type block-quantized weights are decoded to: <see cref="DataType.F32"/> (default) or <see cref="DataType.BF16"/>.</param>
    /// <exception cref="ArgumentException"><paramref name="w"/> is not rank 2 or <paramref name="decodedAs"/> is neither F32 nor BF16.</exception>
    public static WeightInfo Transpose2D(WeightInfo w, string name, DataType? decodedAs = null)
    {
        ArgumentNullException.ThrowIfNull(w);
        if (w.Shape.Rank != 2)
        {
            throw new ArgumentException($"{w.Name}: {w.Shape} is not a matrix.", nameof(w));
        }

        long rows = w.Shape[0].Fixed;
        long columns = w.Shape[1].Fixed;
        var shape = new Shape(columns, rows);
        if (w.Type.BlockSize == 1)
        {
            int element = w.Type.BlockBytes;
            return WeightInfo.Derived(name, w.Type, shape, () =>
            {
                using var pooled = w.ReadPooled();
                ReadOnlySpan<byte> source = pooled.Span;
                var result = new byte[source.Length];
                for (long r = 0; r < rows; r++)
                {
                    for (long c = 0; c < columns; c++)
                    {
                        source.Slice((int)((r * columns + c) * element), element).CopyTo(result.AsSpan((int)((c * rows + r) * element), element));
                    }
                }

                return result;
            });
        }

        var target = decodedAs ?? DataType.F32;
        if (target != DataType.F32 && target != DataType.BF16)
        {
            throw new ArgumentException($"{w.Name}: block weights are transposed as f32 or bf16, not {target}.", nameof(decodedAs));
        }

        return WeightInfo.Derived(name, target, shape, () =>
        {
            var transposed = Transpose(WeightValues.ReadFloats(w), rows, columns, 0, columns);
            if (target == DataType.F32)
            {
                return WeightValues.ToBytes(transposed);
            }

            var bytes = new byte[transposed.LongLength * 2];
            BFloat16.Encode(transposed, bytes);
            return bytes;
        });
    }

    /// <summary>
    /// Columns <c>[firstColumn, firstColumn + columns)</c> of a weight viewed as <c>[rows, totalColumns]</c>, transposed to
    /// <c>[columns, rows]</c> as f32 on first read (any type <see cref="WeightValues"/> decodes).
    /// </summary>
    /// <param name="w">The weight (any shape with <c>rows * totalColumns</c> elements).</param>
    /// <param name="name">The name of the result.</param>
    /// <param name="rows">The rows of the matrix view.</param>
    /// <param name="totalColumns">The columns of the matrix view.</param>
    /// <param name="firstColumn">The first column taken.</param>
    /// <param name="columns">The number of columns taken.</param>
    public static WeightInfo TransposeColumnsF32(WeightInfo w, string name, long rows, long totalColumns, long firstColumn, long columns)
    {
        ArgumentNullException.ThrowIfNull(w);
        return WeightInfo.Derived(name, DataType.F32, new Shape(columns, rows),
            () => WeightValues.ToBytes(Transpose(WeightValues.ReadFloats(w), rows, totalColumns, firstColumn, columns)));
    }

    /// <summary>The transpose <c>[columns, rows]</c> of a row-major <c>[rows, columns]</c> matrix.</summary>
    /// <param name="values">The matrix.</param>
    /// <param name="rows">Its rows.</param>
    /// <param name="columns">Its columns.</param>
    public static float[] Transpose(ReadOnlySpan<float> values, long rows, long columns) => Transpose(values, rows, columns, 0, columns);

    /// <summary>Columns <c>[firstColumn, firstColumn + columns)</c> of a row-major <c>[rows, totalColumns]</c> matrix, transposed to <c>[columns, rows]</c>.</summary>
    /// <param name="values">The matrix.</param>
    /// <param name="rows">Its rows.</param>
    /// <param name="totalColumns">Its columns.</param>
    /// <param name="firstColumn">The first column taken.</param>
    /// <param name="columns">The number of columns taken.</param>
    /// <exception cref="ArgumentException">The matrix is smaller than <c>rows * totalColumns</c> or the columns run past its end.</exception>
    public static float[] Transpose(ReadOnlySpan<float> values, long rows, long totalColumns, long firstColumn, long columns)
    {
        if (values.Length < rows * totalColumns || firstColumn < 0 || columns < 0 || firstColumn + columns > totalColumns)
        {
            throw new ArgumentException($"Columns {firstColumn}+{columns} of a [{rows}, {totalColumns}] matrix do not fit {values.Length} values.", nameof(values));
        }

        var result = new float[columns * rows];
        for (long r = 0; r < rows; r++)
        {
            for (long k = 0; k < columns; k++)
            {
                result[(k * rows) + r] = values[checked((int)((r * totalColumns) + firstColumn + k))];
            }
        }

        return result;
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
