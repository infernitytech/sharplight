using System.Runtime.InteropServices;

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
        _ => throw new ArgumentOutOfRangeException(nameof(r)),
    };

    /// <summary>Transforms whole units (see <see cref="RowBytes"/>) from <paramref name="src"/> into <paramref name="dst"/> (same length).</summary>
    /// <param name="r">The layout to produce.</param>
    /// <param name="k">Logical elements per row.</param>
    /// <param name="src">Source rows in the file layout.</param>
    /// <param name="dst">Receives the rows; must not overlap <paramref name="src"/>.</param>
    /// <exception cref="ArgumentException">The spans differ in length or hold partial rows.</exception>
    public static void Apply(WeightRepack r, long k, ReadOnlySpan<byte> src, Span<byte> dst)
    {
        long rowBytes = RowBytes(r, k);
        if (src.Length != dst.Length || src.Length % rowBytes != 0)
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
            for (int group = 0; group < src.Length / rowBytes; group++)
            {
                PlanarFp4Group(src.Slice((int)(group * rowBytes), (int)rowBytes), dst.Slice((int)(group * rowBytes), (int)rowBytes), (int)k,
                    r == WeightRepack.Nvfp4GsPlanar);
            }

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
    // rows' g (of their first block), zeros after.
    private static void PlanarFp4Group(ReadOnlySpan<byte> src, Span<byte> dst, int k, bool gs)
    {
        int blockBytes = gs ? 40 : 36, head = gs ? 4 : 0, blocks = k / 64;
        var codes = dst[..(Fp4GroupRows * k / 2)];
        var scales = dst.Slice(Fp4GroupRows * k / 2, Fp4GroupRows * k / 16);
        var rest = dst[(Fp4GroupRows * (k / 2 + k / 16))..];
        rest.Clear();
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
