using System.Runtime.InteropServices;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

/// <summary>Host-side weight layout transforms, applied row by row during upload (backend-neutral).</summary>
internal static class WeightRepacker
{
    /// <summary>Rows repacked together by <see cref="WeightRepack.Mxfp4Split"/>.</summary>
    public const int Mxfp4GroupRows = 16;

    /// <summary>Rows repacked together by <see cref="WeightRepack.Fp8B128Grouped"/>.</summary>
    public const int Fp8GroupRows = 128;

    /// <summary>Rows repacked together by <see cref="WeightRepack.Nvfp4Planar"/> and <see cref="WeightRepack.Nvfp4GsPlanar"/>.</summary>
    public const int Fp4GroupRows = 128;

    /// <summary>
    /// Bytes of one repacked unit (a row, or a row group for <see cref="WeightRepack.Mxfp4Split"/> and
    /// <see cref="WeightRepack.Fp8B128Grouped"/>) of rows with <paramref name="k"/> logical elements.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Unknown layout.</exception>
    public static long RowBytes(WeightRepack r, long k) => r switch
    {
        WeightRepack.Q8_0Split => k / 32 * 34,
        WeightRepack.Mxfp4Split => Mxfp4GroupRows * (k / 32 * 17),
        WeightRepack.Fp8B32Split => k / 32 * 36,
        WeightRepack.Fp8B128Split => k / 128 * 132,
        WeightRepack.Fp8B128Grouped or WeightRepack.Fp8B128GroupedUe8m0 => Fp8GroupRows * (k / 128 * 132),
        WeightRepack.Bf16ToF16 => 2 * k,
        WeightRepack.Nvfp4Planar => Fp4GroupRows * (k / 64 * 36),
        WeightRepack.Nvfp4GsPlanar => Fp4GroupRows * (k / 64 * 40),
        WeightRepack.Q4zG32Compact => k / 32 * 20,
        _ => throw new ArgumentOutOfRangeException(nameof(r)),
    };

    /// <summary>
    /// Bytes of one unit (see <see cref="RowBytes"/>) after repacking: the source unit's bytes for every layout but
    /// <see cref="WeightRepack.Nvfp4GsPlanar"/>, whose 128-row groups drop the source's repeated per-block g (<see cref="PlanarFp4GsGroupBytes"/>),
    /// and <see cref="WeightRepack.Q4zG32Compact"/> (148 bytes per 256 values instead of 160).
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Unknown layout.</exception>
    public static long RepackedRowBytes(WeightRepack r, long k) => r switch
    {
        WeightRepack.Nvfp4GsPlanar => PlanarFp4GsGroupBytes(k),
        WeightRepack.Q4zG32Compact => k / 256 * Q4zCompactBlockBytes,
        _ => RowBytes(r, k),
    };

    /// <summary>Bytes of one <see cref="ShaderTypes.Q4Z_G32C"/> block (256 values).</summary>
    public const int Q4zCompactBlockBytes = 148;

    /// <summary>
    /// Bytes of <paramref name="sourceBytes"/> source bytes (whole units) after repacking with <paramref name="r"/>; <paramref name="sourceBytes"/>
    /// itself for <see cref="WeightRepack.None"/>.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="sourceBytes"/> holds a partial unit.</exception>
    public static long RepackedBytes(WeightRepack r, long k, long sourceBytes)
    {
        if (r == WeightRepack.None)
        {
            return sourceBytes;
        }

        long unit = RowBytes(r, k);
        if (sourceBytes % unit != 0)
        {
            throw new ArgumentException("Repack needs whole rows.", nameof(sourceBytes));
        }

        return sourceBytes / unit * RepackedRowBytes(r, k);
    }

    /// <summary>
    /// Bytes of one 128-row group of <see cref="WeightRepack.Nvfp4GsPlanar"/> rows of <paramref name="k"/> values: 128 · (K/2 code bytes +
    /// K/16 scale bytes + the row's f32 g), the group stride of <see cref="ShaderTypes.NVFP4P_GS"/> matrices (#1269).
    /// </summary>
    public static long PlanarFp4GsGroupBytes(long k) => Fp4GroupRows * (k / 2 + k / 16 + 4);

    /// <summary>
    /// Bytes of <paramref name="rows"/> rows of <paramref name="k"/> values of a weight stored as <paramref name="type"/>, as they lie in
    /// device memory: <see cref="ShaderTypes.NVFP4P_GS"/> in whole 128-row groups of <see cref="PlanarFp4GsGroupBytes"/> (its type size,
    /// 40 bytes per 64 values, is the source's and must not be used for addressing), every other type its <see cref="DataType.ByteSize"/>.
    /// </summary>
    /// <exception cref="ArgumentException">An NVFP4P_GS row count that is not a multiple of 128.</exception>
    public static long DeviceRowsBytes(DataType type, long k, long rows)
    {
        if (type != ShaderTypes.NVFP4P_GS)
        {
            return type.ByteSize(k) * rows;
        }

        if (rows % Fp4GroupRows != 0)
        {
            throw new ArgumentException($"NVFP4P_GS rows come in groups of {Fp4GroupRows}.", nameof(rows));
        }

        return rows / Fp4GroupRows * PlanarFp4GsGroupBytes(k);
    }

    /// <summary>
    /// Transforms whole units (see <see cref="RowBytes"/>) from <paramref name="src"/> into <paramref name="dst"/> (the same units'
    /// <see cref="RepackedRowBytes"/>).
    /// </summary>
    /// <param name="r">The layout to produce.</param>
    /// <param name="k">Logical elements per row.</param>
    /// <param name="src">Source rows in the file layout.</param>
    /// <param name="dst">Receives the rows; must not overlap <paramref name="src"/>.</param>
    /// <exception cref="ArgumentException">The spans hold different units or partial rows.</exception>
    public static void Apply(WeightRepack r, long k, ReadOnlySpan<byte> src, Span<byte> dst)
    {
        long rowBytes = RowBytes(r, k);
        if (src.Length % rowBytes != 0 || dst.Length != RepackedBytes(r, k, src.Length))
        {
            throw new ArgumentException("Repack needs whole rows.");
        }

        int blocks = (int)(k / 32);
        if (r == WeightRepack.Mxfp4Split)
        {
            for (int group = 0; group < src.Length / rowBytes; group++)
            {
                SplitMxfp4Group(src.Slice((int)(group * rowBytes), (int)rowBytes), dst.Slice((int)(group * rowBytes), (int)rowBytes), blocks);
            }

            return;
        }

        if (r is WeightRepack.Fp8B128Grouped or WeightRepack.Fp8B128GroupedUe8m0)
        {
            for (int group = 0; group < src.Length / rowBytes; group++)
            {
                var unit = dst.Slice((int)(group * rowBytes), (int)rowBytes);
                GroupFp8Rows(src.Slice((int)(group * rowBytes), (int)rowBytes), unit, (int)(k / 128));
                if (r == WeightRepack.Fp8B128GroupedUe8m0)
                {
                    Fp8PowerOfTwoScales.Requantize(unit, (int)(k / 128), Fp8GroupRows);
                }
            }

            return;
        }

        if (r is WeightRepack.Nvfp4Planar or WeightRepack.Nvfp4GsPlanar)
        {
            long dstBytes = RepackedRowBytes(r, k);
            for (int group = 0; group < src.Length / rowBytes; group++)
            {
                PlanarFp4Group(src.Slice((int)(group * rowBytes), (int)rowBytes), dst.Slice((int)(group * dstBytes), (int)dstBytes), (int)k,
                    r == WeightRepack.Nvfp4GsPlanar);
            }

            return;
        }

        if (r == WeightRepack.Q4zG32Compact)
        {
            CompactQ4z(src, dst);
            return;
        }

        if (r == WeightRepack.Bf16ToF16)
        {
            ConvertBf16ToF16(MemoryMarshal.Cast<byte, ushort>(src), MemoryMarshal.Cast<byte, Half>(dst));
            return;
        }

        if (r is WeightRepack.Fp8B32Split or WeightRepack.Fp8B128Split)
        {
            int block = r == WeightRepack.Fp8B32Split ? 32 : 128;
            for (int row = 0; row < src.Length / rowBytes; row++)
            {
                SplitFp8Row(src.Slice((int)(row * rowBytes), (int)rowBytes), dst.Slice((int)(row * rowBytes), (int)rowBytes), (int)(k / block), block);
            }

            return;
        }

        for (int row = 0; row < src.Length / rowBytes; row++)
        {
            var s = src.Slice((int)(row * rowBytes), (int)rowBytes);
            var d = dst.Slice((int)(row * rowBytes), (int)rowBytes);
            var scales = d[..(blocks * 2)];
            var quants = d[(blocks * 2)..];
            for (int b = 0; b < blocks; b++)
            {
                var blk = s.Slice(b * 34, 34);
                scales[b * 2] = blk[0];
                scales[b * 2 + 1] = blk[1];
                blk[2..].CopyTo(quants.Slice(b * 32, 32));
            }
        }
    }

    // Q4Z_G32 rows (20-byte blocks { f16 d; f16 z; u8 qs[16] }) → 148-byte blocks of 8 groups { u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] }
    // (WeightRepack.Q4zG32Compact). Every zero point must be an integer code 0..15.
    private static void CompactQ4z(ReadOnlySpan<byte> src, Span<byte> dst)
    {
        int blocks = dst.Length / Q4zCompactBlockBytes;
        for (int b = 0; b < blocks; b++)
        {
            var o = dst.Slice(b * Q4zCompactBlockBytes, Q4zCompactBlockBytes);
            o.Slice(80, 4).Clear();
            for (int i = 0; i < 8; i++)
            {
                var g = src.Slice((b * 8 + i) * 20, 20);
                g[4..].CopyTo(o.Slice(16 * i + (i >= 4 ? 20 : 0), 16));
                g[..2].CopyTo(o.Slice(64 + 2 * i, 2));
                float z = (float)BitConverter.ToHalf(g.Slice(2, 2));
                if (!(z >= 0 && z <= 15 && z == MathF.Floor(z)))
                {
                    throw new InvalidDataException($"Q4Z_G32 compact layout: zero point {z} of group {b * 8 + i} is not an integer code 0..15.");
                }

                o[80 + i / 2] |= (byte)((int)z << (4 * (i & 1)));
            }
        }
    }

    // bf16 → f32 (exact) → f16, rounded to nearest even like the kernels' f32tof16; overflow gives infinities, as there.
    private static void ConvertBf16ToF16(ReadOnlySpan<ushort> src, Span<Half> dst)
    {
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (Half)BitConverter.Int32BitsToSingle(src[i] << 16);
        }
    }

    // One row of { f32 d; u8 q[block] } blocks → all codes, then all scales.
    private static void SplitFp8Row(ReadOnlySpan<byte> src, Span<byte> dst, int blocks, int block)
    {
        var codes = dst[..(blocks * block)];
        var scales = dst[(blocks * block)..];
        for (int b = 0; b < blocks; b++)
        {
            var blk = src.Slice(b * (block + 4), block + 4);
            blk[..4].CopyTo(scales.Slice(b * 4, 4));
            blk[4..].CopyTo(codes.Slice(b * block, block));
        }
    }

    // One 128-row group of rows of { f32 d; u8 q[128] } blocks → the codes of every row (128 bytes per block), then the scales
    // block by block (the 128 rows' scales of a block are adjacent).
    private static void GroupFp8Rows(ReadOnlySpan<byte> src, Span<byte> dst, int blocks)
    {
        var codes = dst[..(Fp8GroupRows * blocks * 128)];
        var scales = dst[(Fp8GroupRows * blocks * 128)..];
        for (int row = 0; row < Fp8GroupRows; row++)
        {
            for (int b = 0; b < blocks; b++)
            {
                var blk = src.Slice((row * blocks + b) * 132, 132);
                blk[..4].CopyTo(scales.Slice((b * Fp8GroupRows + row) * 4, 4));
                blk[4..].CopyTo(codes.Slice((row * blocks + b) * 128, 128));
            }
        }
    }

    // One 128-row group of NVFP4 (36-byte blocks { u8 d[4]; u8 qs[32] }) or NVFP4_GS rows (40-byte blocks { f32 g; u8 d[4]; u8 qs[32] })
    // → the code bytes of every row (K / 2), the scale plane (per 128 values one block of the 128 rows' 8 scale bytes), NVFP4_GS the
    // rows' g (of their first block; dst is then PlanarFp4GsGroupBytes long, the source's other K / 64 - 1 copies of g are dropped).
    private static void PlanarFp4Group(ReadOnlySpan<byte> src, Span<byte> dst, int k, bool gs)
    {
        int blockBytes = gs ? 40 : 36, head = gs ? 4 : 0, blocks = k / 64;
        var codes = dst[..(Fp4GroupRows * k / 2)];
        var scales = dst.Slice(Fp4GroupRows * k / 2, Fp4GroupRows * k / 16);
        var rest = dst[(Fp4GroupRows * (k / 2 + k / 16))..];
        for (int row = 0; row < Fp4GroupRows; row++)
        {
            var rowSrc = src.Slice(row * blocks * blockBytes, blocks * blockBytes);
            if (gs)
            {
                rowSrc[..4].CopyTo(rest.Slice(row * 4, 4));
            }

            for (int b = 0; b < blocks; b++)
            {
                var blk = rowSrc.Slice(b * blockBytes + head, 36);
                blk[4..].CopyTo(codes.Slice(row * k / 2 + b * 32, 32));
                // Sub-blocks 4b .. 4b + 3: block (4b) / 8 of the plane, bytes (4b) % 8 .. + 3 of the row's 8.
                blk[..4].CopyTo(scales.Slice((b / 2) * Fp4GroupRows * 8 + row * 8 + (b & 1) * 4, 4));
            }
        }
    }

    // One 16-row group of 17-byte blocks { u8 e; u8 qs[16] } → codes of every row (16 bytes per block), then the scales block by
    // block (the 16 rows' scales of a block are adjacent).
    private static void SplitMxfp4Group(ReadOnlySpan<byte> src, Span<byte> dst, int blocks)
    {
        var codes = dst[..(Mxfp4GroupRows * blocks * 16)];
        var scales = dst[(Mxfp4GroupRows * blocks * 16)..];
        for (int row = 0; row < Mxfp4GroupRows; row++)
        {
            for (int b = 0; b < blocks; b++)
            {
                var blk = src.Slice((row * blocks + b) * 17, 17);
                scales[b * Mxfp4GroupRows + row] = blk[0];
                blk[1..].CopyTo(codes.Slice((row * blocks + b) * 16, 16));
            }
        }
    }
}
