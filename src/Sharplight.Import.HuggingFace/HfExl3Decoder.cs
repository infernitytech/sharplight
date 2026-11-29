using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Decodes the dense rows of one EXL3 module (layout in <see cref="HfExl3Weights"/>). The output Hadamard mixes 128 output rows, so rows
/// are decoded a block of 128 at a time; the block last decoded is kept until its last row is read (reads are sequential per tensor).
/// Thread-safe.
/// </summary>
internal sealed unsafe class HfExl3Decoder
{
    /// <summary>The order of exllamav3's Hadamard rotations on both sides (<c>had_k</c>, <c>had_n</c>).</summary>
    public const int HadamardSize = 128;

    /// <summary>Tile element (row-major 16 x 16) of each trellis position (exllamav3 <c>tensor_core_perm</c>).</summary>
    private static readonly int[] s_tilePermutation = TilePermutation();

    /// <summary>The entries of exllamav3's scaled Hadamard matrix: <c>±float(1 / sqrt(128))</c>.</summary>
    private static readonly double s_scale = (float)(1 / Math.Sqrt(HadamardSize));

    private readonly SafetensorsTensor _trellis;
    private readonly int _bits;
    private readonly bool _half;
    private readonly HfExl3Codebook _codebook;
    private readonly Half[] _suh;
    private readonly Half[] _svh;
    private readonly int _tileWords;
    private readonly Lock _gate = new();
    private Half[]? _rows;
    private int _block = -1;

    public HfExl3Decoder(SafetensorsTensor trellis, int height, int width, int bits, bool half, HfExl3Codebook codebook, Half[] suh, Half[] svh)
    {
        _trellis = trellis;
        Height = height;
        Width = width;
        _bits = bits;
        _half = half;
        _codebook = codebook;
        _suh = suh;
        _svh = svh;
        _tileWords = (int)trellis.Shape[2] / 2;
    }

    /// <summary>Input features K (rows of the rotated weight, columns of the dense one).</summary>
    public int Height { get; }

    /// <summary>Output features N.</summary>
    public int Width { get; }

    /// <summary>Writes dense output row <paramref name="n"/> (K f16 values) into <paramref name="destination"/>.</summary>
    public void DecodeRow(long n, Span<byte> destination)
    {
        int block = (int)(n / HadamardSize);
        int inBlock = (int)(n % HadamardSize);
        lock (_gate)
        {
            if (_block != block || _rows is null)
            {
                _rows ??= ArrayPool<Half>.Shared.Rent(HadamardSize * Height);
                DecodeBlock(block, _rows);
                _block = block;
            }

            MemoryMarshal.AsBytes(_rows.AsSpan(inBlock * Height, Height)).CopyTo(destination);
            if (inBlock == HadamardSize - 1)
            {
                ArrayPool<Half>.Shared.Return(_rows);
                _rows = null;
                _block = -1;
            }
        }
    }

    /// <summary>
    /// The rotated weight W' of output columns <c>128 block .. 128 block + 127</c> as exllamav3's <c>reconstruct_slice</c> writes it:
    /// [K, 128] row-major f16.
    /// </summary>
    public void ReconstructRotated(int block, Span<Half> destination)
    {
        Span<Half> tile = stackalloc Half[256];
        int tilesN = (int)_trellis.Shape[1];
        for (int tk = 0; tk < Height / 16; tk++)
        {
            for (int c8 = 0; c8 < HadamardSize / 16; c8++)
            {
                DecodeTile(_trellis.Pointer + ((long)tk * tilesN + block * (HadamardSize / 16) + c8) * _tileWords * 4L, tile);
                for (int e = 0; e < 256; e++)
                {
                    destination[(tk * 16 + e / 16) * HadamardSize + c8 * 16 + e % 16] = tile[e];
                }
            }
        }
    }

    /// <summary>Dense rows <c>128 block ..</c> ([128, K] f16) of the module.</summary>
    private void DecodeBlock(int block, Half[] rows)
    {
        int size = HadamardSize * Height;
        var rotated = ArrayPool<Half>.Shared.Rent(size);
        var a = ArrayPool<double>.Shared.Rent(size);
        var t = ArrayPool<double>.Shared.Rent(size);
        try
        {
            ReconstructRotated(block, rotated);
            for (int i = 0; i < size; i++)
            {
                a[i] = (double)rotated[i];
            }

            // Left: H over each 128-row block of W' (rows k, vectors across the 128 columns), rounded, times suh; stored transposed.
            for (int k0 = 0; k0 < Height; k0 += HadamardSize)
            {
                Butterflies(a.AsSpan(k0 * HadamardSize, HadamardSize * HadamardSize), HadamardSize);
            }

            for (int k = 0; k < Height; k++)
            {
                float sign = (float)_suh[k];
                for (int j = 0; j < HadamardSize; j++)
                {
                    t[j * Height + k] = (double)(Half)((float)(Half)(a[k * HadamardSize + j] * s_scale) * sign);
                }
            }

            // Right: H over the 128 columns (rows j of the transposed block, vectors across k), rounded, times svh.
            Butterflies(t.AsSpan(0, size), Height);
            for (int j = 0; j < HadamardSize; j++)
            {
                float scale = (float)_svh[block * HadamardSize + j];
                for (int k = 0; k < Height; k++)
                {
                    rows[j * Height + k] = (Half)((float)(Half)(t[j * Height + k] * s_scale) * scale);
                }
            }
        }
        finally
        {
            ArrayPool<Half>.Shared.Return(rotated);
            ArrayPool<double>.Shared.Return(a);
            ArrayPool<double>.Shared.Return(t);
        }
    }

    /// <summary>
    /// The unnormalized Sylvester Walsh-Hadamard transform over 128 rows of <paramref name="rowLength"/> values each (row i becomes
    /// <c>sum_r H[i, r] row r</c>), exact in double for f16 inputs.
    /// </summary>
    private static void Butterflies(Span<double> rows, int rowLength)
    {
        for (int h = 1; h < HadamardSize; h <<= 1)
        {
            for (int i = 0; i < HadamardSize; i += 2 * h)
            {
                for (int r = i; r < i + h; r++)
                {
                    var x = rows.Slice(r * rowLength, rowLength);
                    var y = rows.Slice((r + h) * rowLength, rowLength);
                    var xv = MemoryMarshal.Cast<double, Vector<double>>(x);
                    var yv = MemoryMarshal.Cast<double, Vector<double>>(y);
                    for (int v = 0; v < xv.Length; v++)
                    {
                        var p = xv[v];
                        var q = yv[v];
                        xv[v] = p + q;
                        yv[v] = p - q;
                    }

                    for (int c = xv.Length * Vector<double>.Count; c < rowLength; c++)
                    {
                        double p = x[c];
                        double q = y[c];
                        x[c] = p + q;
                        y[c] = p - q;
                    }
                }
            }
        }
    }

    /// <summary>Decodes the 256 values of one tile into row-major order.</summary>
    private void DecodeTile(byte* words, Span<Half> tile)
    {
        int streamBits = _tileWords * 32;
        int pairBits = 2 * _bits + 1;
        for (int t = 0; t < 256; t++)
        {
            int end = _half ? (t >> 1) * pairBits + ((t & 1) != 0 ? pairBits : _bits) : (t + 1) * _bits;
            end += streamBits;
            int low = (end - 16) / 32;
            int high = (end - 1) / 32;
            int shift = (high + 1) * 32 - end;
            ulong merged = ((ulong)Word(words, low % _tileWords) << 32) | Word(words, high % _tileWords);
            uint state = (uint)(merged >> shift) & 0xFFFF;
            tile[s_tilePermutation[t]] = Decode(state);
        }
    }

    private static uint Word(byte* words, int index)
    {
        return BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(words + index * 4L, 4));
    }

    /// <summary>The codebook value of a 16-bit trellis state (exllamav3 <c>decode_3inst&lt;cb&gt;</c>).</summary>
    private Half Decode(uint state)
    {
        switch (_codebook)
        {
            case HfExl3Codebook.Mul1:
            {
                uint x = state * 0x83DCD12Du;
                uint sum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24) + 0x6400u;
                double h = (double)BitConverter.UInt16BitsToHalf((ushort)sum);
                // __hfma: one rounding of h * k_inv + k_bias (exact in double).
                return (Half)(h * (double)BitConverter.UInt16BitsToHalf(0x1EEE) + (double)BitConverter.UInt16BitsToHalf(0xC931));
            }

            default:
            {
                uint x = _codebook == HfExl3Codebook.Mcg ? state * 0xCBAC1FEDu : state * 89226354u + 64248484u;
                x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
                return (Half)((float)BitConverter.UInt16BitsToHalf((ushort)x) + (float)BitConverter.UInt16BitsToHalf((ushort)(x >> 16)));
            }
        }
    }

    private static int[] TilePermutation()
    {
        var permutation = new int[256];
        for (int t = 0; t < 32; t++)
        {
            int r0 = t % 4 * 2;
            int c0 = t / 4;
            int[] rows = [r0, r0 + 1, r0 + 8, r0 + 9];
            for (int i = 0; i < 8; i++)
            {
                permutation[t * 8 + i] = rows[i % 4] * 16 + c0 + (i < 4 ? 0 : 8);
            }
        }

        return permutation;
    }
}
