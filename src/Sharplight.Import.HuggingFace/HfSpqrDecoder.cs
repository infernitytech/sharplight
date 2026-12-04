using System.Buffers.Binary;
using Sharplight.Import.Safetensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Decodes one output row of a SpQR module to f16 (layout in <see cref="HfSpqrWeights"/>), operation by operation as spqr_quant's
/// <c>dequantize_compressed</c> computes it.
/// </summary>
internal sealed unsafe class HfSpqrDecoder(SafetensorsTensor dense, SafetensorsTensor offsets, SafetensorsTensor values, bool csr, int columns, int[] target)
{
    private const int Tile = HfSpqrWeights.Tile;

    /// <summary>Writes output row <paramref name="row"/> (K f16 values, in the original input order) into <paramref name="destination"/>.</summary>
    public void DecodeRow(long row, Span<byte> destination)
    {
        long tileRow = row / Tile;
        int inTile = (int)(row % Tile);
        int tiles = columns / Tile;
        var sum = new float[columns];
        for (int t = 0; t < tiles; t++)
        {
            long first = (tileRow * tiles + t) * Tile;
            ulong second = 0;
            for (int r = 0; r < Tile; r++)
            {
                second |= (Word(first + r) >> 54) << (8 * (r / 2));
            }

            float scaleScale = Half16(second);
            float scaleZero = Half16(second >> 32);
            float zeroScale = Half16(second >> 16);
            float zeroZero = Half16(second >> 48);
            ulong word = Word(first + inTile);
            float scale = Dequantize(word & 7, scaleScale, scaleZero);
            float zero = Dequantize((word >> 3) & 7, zeroScale, zeroZero);
            for (int j = 0; j < Tile; j++)
            {
                sum[t * Tile + j] = Dequantize((word >> (6 + 3 * j)) & 7, scale, zero);
            }
        }

        if (csr)
        {
            Add(sum, Offset(row), Offset(row + 1), -1);
        }
        else
        {
            Add(sum, Offset(tileRow), Offset(tileRow + 1), inTile);
        }

        for (int j = 0; j < columns; j++)
        {
            BinaryPrimitives.WriteHalfLittleEndian(destination[(target[j] * 2)..], (Half)sum[j]);
        }
    }

    /// <summary>f16(s * f16(q - z)) with f16 operands, as CUDA's host half operators round each step.</summary>
    private static float Dequantize(ulong code, float scale, float zero) => (float)(Half)(scale * (float)(Half)(code - zero));

    private static float Half16(ulong bits) => (float)BitConverter.UInt16BitsToHalf((ushort)bits);

    /// <summary>Adds the outliers of entries [<paramref name="start"/>, <paramref name="end"/>); with PTCSR only those of tile row <paramref name="inTile"/>.</summary>
    private void Add(float[] sum, long start, long end, int inTile)
    {
        for (long e = start; e < end; e++)
        {
            if (inTile >= 0 && e % Tile != inTile)
            {
                continue;
            }

            uint entry = BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(values.Pointer + e * 4, 4));
            int column = (int)(entry & 0xFFFF);
            if (column >= columns)
            {
                throw new NotSupportedException($"SpQR outlier column {column} beyond the {columns} inputs.");
            }

            sum[column] += Half16(entry >> 16);
        }
    }

    private long Offset(long index) => BinaryPrimitives.ReadInt32LittleEndian(new ReadOnlySpan<byte>(offsets.Pointer + index * 4, 4));

    private ulong Word(long index) => BinaryPrimitives.ReadUInt64LittleEndian(new ReadOnlySpan<byte>(dense.Pointer + index * 8, 8));
}
