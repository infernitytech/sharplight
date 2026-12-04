using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Import.Safetensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Decodes the dense rows of one EXL3 module (layout in <see cref="HfExl3Weights"/>). The Hadamard rotations mix 128 input and 128 output
/// features, so the weight is decoded in independent 128 x 128 tiles, in parallel, a window of 128-row blocks at a time; the window last
/// decoded is kept for the next read (reads are sequential per tensor). Thread-safe.
/// </summary>
internal sealed unsafe class HfExl3Decoder
{
    /// <summary>The order of exllamav3's Hadamard rotations on both sides (<c>had_k</c>, <c>had_n</c>).</summary>
    public const int HadamardSize = 128;

    /// <summary>Values of a 128 x 128 tile.</summary>
    private const int TileSize = HadamardSize * HadamardSize;

    /// <summary>128 x 128 tiles decoded at once when a module has that many (8 MB of f16 values): work for all cores also in narrow modules.</summary>
    private const int WindowTiles = 256;

    /// <summary>Tile element (row-major 16 x 16) of each trellis position (exllamav3 <c>tensor_core_perm</c>).</summary>
    private static readonly byte[] s_tilePermutation = TilePermutation();

    /// <summary>
    /// exllamav3's scaled Sylvester Hadamard matrix, <c>±float(1 / sqrt(128))</c>: entry (i, r) is negative when i &amp; r has an odd number of bits.
    /// </summary>
    private static readonly float[] s_hadamard = ScaledHadamard();

    /// <summary>The values of all 16-bit states per codebook, built on first use.</summary>
    private static readonly Lazy<float[]>[] s_codebooks =
        [.. Enum.GetValues<HfExl3Codebook>().Select(codebook => new Lazy<float[]>(() => [.. Enumerable.Range(0, 1 << 16).Select(state => (float)Decode(codebook, (uint)state))]))];

    private readonly SafetensorsTensor _trellis;
    private readonly float[] _codebook;
    private readonly float[] _suh;
    private readonly float[] _svh;
    private readonly int _tileWords;
    private readonly int[] _stateWord = new int[256];
    private readonly int[] _stateShift = new int[256];
    private readonly int _windowBlocks;
    private readonly Lock _gate = new();
    // Weak, so that the windows of tensors that were only read in part (samples, slices) do not stay resident.
    private readonly WeakReference<Half[]?> _rows = new(null);
    private int _window = -1;

    /// <param name="trellis">The module's trellis codes.</param>
    /// <param name="height">Stored input features K (padded to a multiple of 128).</param>
    /// <param name="width">Stored output features N (padded to a multiple of 128).</param>
    /// <param name="bits">Whole bits per value.</param>
    /// <param name="half">Whether the rate is <paramref name="bits"/> + 0.5.</param>
    /// <param name="codebook">The procedural codebook.</param>
    /// <param name="suh">The input signs / scales [K].</param>
    /// <param name="svh">The output signs / scales [N].</param>
    public HfExl3Decoder(SafetensorsTensor trellis, int height, int width, int bits, bool half, HfExl3Codebook codebook, Half[] suh, Half[] svh)
    {
        _trellis = trellis;
        Height = height;
        Width = width;
        Inputs = height;
        Outputs = width;
        _codebook = s_codebooks[(int)codebook].Value;
        _suh = Array.ConvertAll(suh, value => (float)value);
        _svh = Array.ConvertAll(svh, value => (float)value);
        _tileWords = (int)trellis.Shape[2] / 2;
        _windowBlocks = Math.Clamp(WindowTiles / (height / HadamardSize), 1, width / HadamardSize);

        // Each state is the 16 bits ending at its position's last bit, at most two words of the tile with the last one repeated in front.
        int pairBits = 2 * bits + 1;
        for (int t = 0; t < 256; t++)
        {
            int end = half ? (t >> 1) * pairBits + ((t & 1) != 0 ? pairBits : bits) : (t + 1) * bits;
            end += 32; // the repeated word
            _stateWord[t] = Math.Min((end - 16) / 32, _tileWords - 1);
            _stateShift[t] = (_stateWord[t] + 2) * 32 - end;
        }
    }

    /// <summary>Stored input features K (rows of the rotated weight).</summary>
    public int Height { get; }

    /// <summary>Stored output features N.</summary>
    public int Width { get; }

    /// <summary>The module's real input features, at most <see cref="Height"/> (<see cref="HfExl3Padding"/>): the length of a dense row.</summary>
    public int Inputs { get; init; }

    /// <summary>The module's real output features, at most <see cref="Width"/>: the number of dense rows.</summary>
    public int Outputs { get; init; }

    /// <summary>Writes dense output row <paramref name="n"/> (<see cref="Inputs"/> f16 values) into <paramref name="destination"/>.</summary>
    public void DecodeRow(long n, Span<byte> destination)
    {
        int windowRows = _windowBlocks * HadamardSize;
        int window = (int)(n / windowRows);
        int row = (int)(n % windowRows);
        lock (_gate)
        {
            if (!_rows.TryGetTarget(out var rows))
            {
                rows = GC.AllocateUninitializedArray<Half>(windowRows * Inputs);
                _rows.SetTarget(rows);
                _window = -1;
            }

            if (_window != window)
            {
                _window = -1; // in case the decode fails
                DecodeWindow(window, rows);
                _window = window;
            }

            MemoryMarshal.AsBytes(rows.AsSpan(row * Inputs, Inputs)).CopyTo(destination);
        }
    }

    /// <summary>
    /// The rotated weight W' of output columns <c>128 block .. 128 block + 127</c> as exllamav3's <c>reconstruct_slice</c> writes it:
    /// [K, 128] row-major f16.
    /// </summary>
    public void ReconstructRotated(int block, Span<Half> destination)
    {
        var tile = new float[TileSize];
        for (int k = 0; k < Height / HadamardSize; k++)
        {
            ReconstructTile(block, k, tile);
            for (int i = 0; i < TileSize; i++)
            {
                destination[k * TileSize + i] = (Half)tile[i];
            }
        }
    }

    /// <summary>Tile (<paramref name="k"/>, <paramref name="block"/>) of the rotated weight: [128, 128] row-major, rows along K.</summary>
    private void ReconstructTile(int block, int k, Span<float> destination)
    {
        const int cores = HadamardSize / 16;
        long tilesN = _trellis.Shape[1];
        fixed (float* target = destination)
        {
            for (int r = 0; r < cores; r++)
            {
                for (int c = 0; c < cores; c++)
                {
                    byte* words = _trellis.Pointer + ((k * cores + r) * tilesN + block * cores + c) * _tileWords * 4;
                    DecodeCore(words, target + (r * HadamardSize + c) * 16);
                }
            }
        }
    }

    /// <summary>Dense rows of the blocks of one window ([128 blocks, <see cref="Inputs"/>] f16).</summary>
    private void DecodeWindow(int window, Half[] rows)
    {
        int firstBlock = window * _windowBlocks;
        int blocks = Math.Min(_windowBlocks, (Outputs + HadamardSize - 1) / HadamardSize - firstBlock);
        int tiles = (Inputs + HadamardSize - 1) / HadamardSize;
        fixed (Half* pinned = rows)
        {
            nint target = (nint)pinned;
            // The scheduler of the load that reads (or the pool's): a tile takes tens of microseconds.
            Parallel.For(0, blocks * tiles, new ParallelOptions { TaskScheduler = TaskScheduler.Current }, i =>
                DecodeTile(firstBlock + i / tiles, i % tiles, (Half*)target + (long)(i / tiles) * HadamardSize * Inputs));
        }
    }

    /// <summary>The dense values of one 128 x 128 tile into the rows of its block (<paramref name="block"/> starts at <paramref name="rows"/>).</summary>
    [SkipLocalsInit]
    private void DecodeTile(int block, int k, Half* rows)
    {
        var sourceArray = ArrayPool<float>.Shared.Rent(TileSize);
        var targetArray = ArrayPool<float>.Shared.Rent(TileSize);
        try
        {
            var source = sourceArray.AsSpan(0, TileSize);
            var target = targetArray.AsSpan(0, TileSize);
            ReconstructTile(block, k, source);

            // Left: H over the tile's 128 rows of K (vectors across the 128 outputs), rounded, times suh, rounded; then transposed.
            Rotate(source, target);
            int k0 = k * HadamardSize;
            for (int r = 0; r < HadamardSize; r++)
            {
                RoundScaleRound(target.Slice(r * HadamardSize, HadamardSize), _suh[k0 + r]);
            }

            for (int r = 0; r < HadamardSize; r++)
            {
                for (int c = 0; c < HadamardSize; c++)
                {
                    source[c * HadamardSize + r] = target[r * HadamardSize + c];
                }
            }

            // Right: H over the 128 outputs (vectors across K), rounded, times svh, rounded.
            Rotate(source, target);
            int n0 = block * HadamardSize;
            int inputs = Math.Min(HadamardSize, Inputs - k0);
            int outputs = Math.Min(HadamardSize, Outputs - n0);
            Span<Half> halves = stackalloc Half[HadamardSize];
            for (int c = 0; c < outputs; c++)
            {
                var row = target.Slice(c * HadamardSize, HadamardSize);
                RoundScaleRound(row, _svh[n0 + c]);
                ToHalf(row, halves);
                halves[..inputs].CopyTo(new Span<Half>(rows + (long)c * Inputs + k0, inputs));
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(sourceArray);
            ArrayPool<float>.Shared.Return(targetArray);
        }
    }

    /// <summary><c>f16(f16(x) * scale)</c> of 128 values in place, kept as float32.</summary>
    private static void RoundScaleRound(Span<float> values, float scale)
    {
        var factor = new Vector<float>(scale);
        foreach (ref var v in MemoryMarshal.Cast<float, Vector<float>>(values))
        {
            v = RoundToF16(RoundToF16(v) * factor);
        }
    }

    /// <summary>
    /// Values rounded to F16 (to nearest, ties to even, from 65520 to infinity) as float32: adding and subtracting 2^13 times a value's power of two
    /// (at least F16's smallest normal, 2^-14) rounds to F16's last bit there.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> RoundToF16(Vector<float> x)
    {
        var sign = Vector.AsVectorUInt32(x) & new Vector<uint>(0x80000000);
        var magnitude = Vector.Abs(x);
        var exponent = Vector.AsVectorUInt32(magnitude) & new Vector<uint>(0x7F800000);
        exponent = Vector.Min(Vector.Max(exponent, new Vector<uint>(113u << 23)), new Vector<uint>(230u << 23));
        var magic = Vector.AsVectorSingle(exponent + new Vector<uint>(13u << 23));
        var rounded = magnitude + magic - magic;
        rounded = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(rounded, new Vector<float>(65536f)), new Vector<float>(float.PositiveInfinity), rounded);
        return Vector.AsVectorSingle(Vector.AsVectorUInt32(rounded) | sign);
    }

    /// <summary>Converts 128 float32 values that are exact F16 values.</summary>
    private static void ToHalf(ReadOnlySpan<float> values, Span<Half> destination)
    {
        var source = MemoryMarshal.Cast<float, Vector<float>>(values);
        var target = MemoryMarshal.Cast<Half, Vector<ushort>>(destination);
        for (int i = 0; i < target.Length; i++)
        {
            target[i] = Vector.Narrow(HalfBits(source[2 * i]), HalfBits(source[2 * i + 1]));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<uint> HalfBits(Vector<float> x)
    {
        var bits = Vector.AsVectorUInt32(x);
        var magnitude = bits & new Vector<uint>(0x7FFFFFFF);
        var normal = (magnitude >> 13) - new Vector<uint>(112u << 10);
        var subnormal = Vector.AsVectorUInt32(Vector.ConvertToInt32(Vector.AsVectorSingle(magnitude) * new Vector<float>(1 << 24)));
        var special = Vector.ConditionalSelect(Vector.GreaterThan(magnitude, new Vector<uint>(0x7F800000)), new Vector<uint>(0x7E00), new Vector<uint>(0x7C00));
        var half = Vector.ConditionalSelect(Vector.LessThan(magnitude, new Vector<uint>(113u << 23)), subnormal, normal);
        half = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(magnitude, new Vector<uint>(0x7F800000)), special, half);
        return half | ((bits >> 16) & new Vector<uint>(0x8000));
    }

    /// <summary>
    /// The scaled Sylvester Hadamard matrix times a 128 x 128 tile: every output is one float32 FMA chain over input rows 0 to 127, the
    /// arithmetic of the matrix product exllamav3 runs, so the rounding is its rounding. A fast transform rounds differently, but the first
    /// 2^m terms of a chain depend only on the low m bits of the output row, so the chains share those prefixes: a third fewer FMAs.
    /// </summary>
    private static void Rotate(ReadOnlySpan<float> source, Span<float> target)
    {
        int lanes = Vector<float>.Count;
        int strip = 8 * lanes;
        fixed (float* x = source, y = target, hadamard = s_hadamard)
        {
            for (int c = 0; c < HadamardSize; c += strip)
            {
                // Row 0 starts the only chain (its sum with 0 turns a negative zero positive); rows 2^m .. 2^(m + 1) - 1 then extend 2^(m + 1) chains.
                var scale = new Vector<float>(hadamard[0]);
                for (int v = 0; v < 8; v++)
                {
                    Vector.FusedMultiplyAdd(scale, Vector.Load(x + c + v * lanes), Vector<float>.Zero).Store(y + c + v * lanes);
                }

                for (int half = 1; half < HadamardSize; half *= 2)
                {
                    // Descending, as chain i reads its prefix from row i mod half, which the last iterations overwrite.
                    for (int i = 2 * half - 1; i >= 0; i--)
                    {
                        float* prefix = y + (i & (half - 1)) * HadamardSize + c;
                        float* signs = hadamard + i * HadamardSize;
                        var s0 = Vector.Load(prefix);
                        var s1 = Vector.Load(prefix + lanes);
                        var s2 = Vector.Load(prefix + 2 * lanes);
                        var s3 = Vector.Load(prefix + 3 * lanes);
                        var s4 = Vector.Load(prefix + 4 * lanes);
                        var s5 = Vector.Load(prefix + 5 * lanes);
                        var s6 = Vector.Load(prefix + 6 * lanes);
                        var s7 = Vector.Load(prefix + 7 * lanes);
                        float* row = x + half * HadamardSize + c;
                        for (int r = half; r < 2 * half; r++)
                        {
                            var h = new Vector<float>(signs[r]);
                            s0 = Vector.FusedMultiplyAdd(h, Vector.Load(row), s0);
                            s1 = Vector.FusedMultiplyAdd(h, Vector.Load(row + lanes), s1);
                            s2 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 2 * lanes), s2);
                            s3 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 3 * lanes), s3);
                            s4 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 4 * lanes), s4);
                            s5 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 5 * lanes), s5);
                            s6 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 6 * lanes), s6);
                            s7 = Vector.FusedMultiplyAdd(h, Vector.Load(row + 7 * lanes), s7);
                            row += HadamardSize;
                        }

                        float* chain = y + i * HadamardSize + c;
                        s0.Store(chain);
                        s1.Store(chain + lanes);
                        s2.Store(chain + 2 * lanes);
                        s3.Store(chain + 3 * lanes);
                        s4.Store(chain + 4 * lanes);
                        s5.Store(chain + 5 * lanes);
                        s6.Store(chain + 6 * lanes);
                        s7.Store(chain + 7 * lanes);
                    }
                }
            }
        }
    }

    /// <summary>Decodes the 256 values of one 16 x 16 trellis tile into the rows (stride 128) at <paramref name="target"/>.</summary>
    [SkipLocalsInit]
    private void DecodeCore(byte* words, float* target)
    {
        // The stream is cyclic: the window of the first positions starts in the last word.
        uint* stream = stackalloc uint[_tileWords + 1];
        stream[0] = Word(words, _tileWords - 1);
        for (int i = 0; i < _tileWords; i++)
        {
            stream[i + 1] = Word(words, i);
        }

        fixed (byte* permutation = s_tilePermutation)
        fixed (float* codebook = _codebook)
        fixed (int* stateWord = _stateWord, stateShift = _stateShift)
        {
            for (int t = 0; t < 256; t++)
            {
                int word = stateWord[t];
                ulong merged = ((ulong)stream[word] << 32) | stream[word + 1];
                int element = permutation[t];
                target[(element >> 4) * HadamardSize + (element & 15)] = codebook[(ushort)(merged >> stateShift[t])];
            }
        }
    }

    private static uint Word(byte* words, int index)
    {
        return BinaryPrimitives.ReadUInt32LittleEndian(new ReadOnlySpan<byte>(words + index * 4L, 4));
    }

    private static float[] ScaledHadamard()
    {
        float scale = (float)(1 / Math.Sqrt(HadamardSize));
        var matrix = new float[TileSize];
        for (int i = 0; i < HadamardSize; i++)
        {
            for (int r = 0; r < HadamardSize; r++)
            {
                matrix[i * HadamardSize + r] = (BitOperations.PopCount((uint)(i & r)) & 1) != 0 ? -scale : scale;
            }
        }

        return matrix;
    }

    /// <summary>The codebook value of a 16-bit trellis state (exllamav3 <c>decode_3inst&lt;cb&gt;</c>).</summary>
    private static Half Decode(HfExl3Codebook codebook, uint state)
    {
        switch (codebook)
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
                uint x = codebook == HfExl3Codebook.Mcg ? state * 0xCBAC1FEDu : state * 89226354u + 64248484u;
                x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
                return (Half)((float)BitConverter.UInt16BitsToHalf((ushort)x) + (float)BitConverter.UInt16BitsToHalf((ushort)(x >> 16)));
            }
        }
    }

    private static byte[] TilePermutation()
    {
        var permutation = new byte[256];
        for (int t = 0; t < 32; t++)
        {
            int r0 = t % 4 * 2;
            int c0 = t / 4;
            int[] rows = [r0, r0 + 1, r0 + 8, r0 + 9];
            for (int i = 0; i < 8; i++)
            {
                permutation[t * 8 + i] = (byte)(rows[i % 4] * 16 + c0 + (i < 4 ? 0 : 8));
            }
        }

        return permutation;
    }
}
