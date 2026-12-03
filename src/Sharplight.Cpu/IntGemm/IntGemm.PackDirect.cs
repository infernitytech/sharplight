using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

// Direct weight-panel packers (#321): Q8_0 and Q4_K blocks of four weight rows go straight into the interleaved
// [steps][NR] int32 layout, with the per-group multipliers and offsets written as vectors over the four columns
// (no decoded scratch rows, no separate interleave and scatter). The bytes equal PackB's generic decode + interleave.
internal static unsafe partial class IntGemm
{
    /// <summary><c>SHARPLIGHT_CPU_INT_GEMM_DIRECT_PACK=0</c> keeps the generic decode + interleave for every format (A/B).</summary>
    private static readonly bool s_directPack = FeatureToggles.ReadBool("SHARPLIGHT_CPU_INT_GEMM_DIRECT_PACK") is not false
        && (Sse2.IsSupported || AdvSimd.Arm64.IsSupported);

    /// <summary>
    /// Packs a full panel (<paramref name="cols"/> = <see cref="NR"/>) of Q8_0 or Q4_K rows directly; false (nothing written) for
    /// other formats, edge panels or group sizes, which take the generic path. <paramref name="flip"/> stores the codes as u - 128
    /// (<c>sdot</c> signed chunks), so the caller skips its flip pass.
    /// </summary>
    private static bool TryPackDirect(WeightFormat fmt, byte* w, long rowBytes, int cols, long kb, int kc, int group, bool flip, float shift, int* q, float* pa, float* pb)
    {
        int nr = NR;
        if (!s_directPack || cols != nr || group != IntDot.BlockSize)
        {
            return false;
        }

        switch (fmt)
        {
            case WeightFormat.Q8_0:
                for (int j0 = 0; j0 < nr; j0 += 4)
                {
                    PackQ8_0x4(w + j0 * rowBytes + kb / 32 * 34, rowBytes, kc / 32, flip, shift, q + j0, pa + j0, pb + j0, nr);
                }

                return true;
            case WeightFormat.Q4_K:
                for (int j0 = 0; j0 < nr; j0 += 4)
                {
                    PackQ4_Kx4(w + j0 * rowBytes + kb / 256 * 144, rowBytes, kc / 256, flip, shift, q + j0, pa + j0, pb + j0, nr);
                }

                return true;
            default:
                return false;
        }
    }

    /// <summary>Four Q8_0 rows (u = q + 128, multiplier d, offset -128 d) of <paramref name="nb"/> blocks into columns 0..3 of the panel.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ8_0x4(byte* p, long rowBytes, int nb, bool flip, float shift, int* q, float* pa, float* pb, int nr)
    {
        // Signed (sdot) chunks store u - 128 = q, the stored byte itself.
        byte x = flip ? (byte)0 : (byte)0x80;
        var x128 = Vector128.Create(x);
        var minus128 = Vector128.Create(-128f);
        var vshift = Vector128.Create(shift);
        bool wide = CpuIsa.Use256 && Avx2.IsSupported;
        var x256 = Vector256.Create(x);
        byte* p0 = p;
        byte* p1 = p + rowBytes;
        byte* p2 = p + 2 * rowBytes;
        byte* p3 = p + 3 * rowBytes;
        for (int blk = 0; blk < nb; blk++, p0 += 34, p1 += 34, p2 += 34, p3 += 34)
        {
            int* o = q + (long)blk * 8 * nr;
            if (wide)
            {
                Transpose4x8(
                    (Vector256.Load(p0 + 2) ^ x256).AsInt32(),
                    (Vector256.Load(p1 + 2) ^ x256).AsInt32(),
                    (Vector256.Load(p2 + 2) ^ x256).AsInt32(),
                    (Vector256.Load(p3 + 2) ^ x256).AsInt32(),
                    o,
                    nr);
            }
            else
            {
                Transpose4x4(
                    (Vector128.Load(p0 + 2) ^ x128).AsInt32(),
                    (Vector128.Load(p1 + 2) ^ x128).AsInt32(),
                    (Vector128.Load(p2 + 2) ^ x128).AsInt32(),
                    (Vector128.Load(p3 + 2) ^ x128).AsInt32(),
                    o,
                    nr);
                Transpose4x4(
                    (Vector128.Load(p0 + 18) ^ x128).AsInt32(),
                    (Vector128.Load(p1 + 18) ^ x128).AsInt32(),
                    (Vector128.Load(p2 + 18) ^ x128).AsInt32(),
                    (Vector128.Load(p3 + 18) ^ x128).AsInt32(),
                    o + 4 * nr,
                    nr);
            }

            var d = Vector128.Create(Quant.H(p0), Quant.H(p1), Quant.H(p2), Quant.H(p3));
            d.Store(pa + blk * nr);
            (minus128 * d + vshift * d).Store(pb + blk * nr);
        }
    }

    /// <summary>
    /// Four Q4_K rows (eight 32-value sub-blocks per 256: u = nibble, multiplier d · sc, offset -dmin · m) of <paramref name="nb"/>
    /// super-blocks into columns 0..3 of the panel.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ4_Kx4(byte* p, long rowBytes, int nb, bool flip, float shift, int* q, float* pa, float* pb, int nr)
    {
        byte x = flip ? (byte)0x80 : (byte)0;
        bool wide = CpuIsa.Use256 && Avx2.IsSupported;
        var mask128 = Vector128.Create((byte)0x0F);
        var x128 = Vector128.Create(x);
        var mask256 = Vector256.Create((byte)0x0F);
        var x256 = Vector256.Create(x);
        var vshift = Vector128.Create(shift);
        float* ma = stackalloc float[4 * 8];
        float* mb = stackalloc float[4 * 8];
        byte** rows = stackalloc byte*[4];
        for (int r = 0; r < 4; r++)
        {
            rows[r] = p + r * rowBytes;
        }

        for (int sb = 0; sb < nb; sb++)
        {
            int* o = q + (long)sb * 64 * nr;
            byte* p0 = rows[0] + sb * 144;
            byte* p1 = rows[1] + sb * 144;
            byte* p2 = rows[2] + sb * 144;
            byte* p3 = rows[3] + sb * 144;
            for (int j = 0; j < 4; j++)
            {
                int qo = 16 + 32 * j;
                int* oj = o + 16 * j * nr;
                if (wide)
                {
                    var q0 = Vector256.Load(p0 + qo);
                    var q1 = Vector256.Load(p1 + qo);
                    var q2 = Vector256.Load(p2 + qo);
                    var q3 = Vector256.Load(p3 + qo);
                    Transpose4x8(((q0 & mask256) ^ x256).AsInt32(), ((q1 & mask256) ^ x256).AsInt32(), ((q2 & mask256) ^ x256).AsInt32(), ((q3 & mask256) ^ x256).AsInt32(), oj, nr);
                    Transpose4x8(
                        (Vector256.ShiftRightLogical(q0, 4) ^ x256).AsInt32(),
                        (Vector256.ShiftRightLogical(q1, 4) ^ x256).AsInt32(),
                        (Vector256.ShiftRightLogical(q2, 4) ^ x256).AsInt32(),
                        (Vector256.ShiftRightLogical(q3, 4) ^ x256).AsInt32(),
                        oj + 8 * nr,
                        nr);
                }
                else
                {
                    for (int h = 0; h < 2; h++)
                    {
                        var q0 = Vector128.Load(p0 + qo + 16 * h);
                        var q1 = Vector128.Load(p1 + qo + 16 * h);
                        var q2 = Vector128.Load(p2 + qo + 16 * h);
                        var q3 = Vector128.Load(p3 + qo + 16 * h);
                        Transpose4x4(((q0 & mask128) ^ x128).AsInt32(), ((q1 & mask128) ^ x128).AsInt32(), ((q2 & mask128) ^ x128).AsInt32(), ((q3 & mask128) ^ x128).AsInt32(), oj + 4 * h * nr, nr);
                        Transpose4x4(
                            (Vector128.ShiftRightLogical(q0, 4) ^ x128).AsInt32(),
                            (Vector128.ShiftRightLogical(q1, 4) ^ x128).AsInt32(),
                            (Vector128.ShiftRightLogical(q2, 4) ^ x128).AsInt32(),
                            (Vector128.ShiftRightLogical(q3, 4) ^ x128).AsInt32(),
                            oj + (8 + 4 * h) * nr,
                            nr);
                    }
                }
            }

            // Multipliers / offsets per row and sub-block as IntDot.Decode computes them, then transposed to [group][4 columns].
            for (int r = 0; r < 4; r++)
            {
                byte* pr = rows[r] + sb * 144;
                float d = Quant.H(pr);
                float dmin = Quant.H(pr + 2);
                for (int g = 0; g < 8; g++)
                {
                    Quant.ScaleMin(g, pr + 4, out int sc, out int m);
                    ma[r * 8 + g] = d * sc;
                    mb[r * 8 + g] = -dmin * m;
                }
            }

            float* ga = pa + sb * 8 * nr;
            float* gb = pb + sb * 8 * nr;
            for (int h = 0; h < 2; h++)
            {
                var a0 = Vector128.Load(ma + 4 * h);
                var a1 = Vector128.Load(ma + 8 + 4 * h);
                var a2 = Vector128.Load(ma + 16 + 4 * h);
                var a3 = Vector128.Load(ma + 24 + 4 * h);
                var b0 = Vector128.Load(mb + 4 * h);
                var b1 = Vector128.Load(mb + 8 + 4 * h);
                var b2 = Vector128.Load(mb + 16 + 4 * h);
                var b3 = Vector128.Load(mb + 24 + 4 * h);
                Transpose(ref a0, ref a1, ref a2, ref a3);
                Transpose(ref b0, ref b1, ref b2, ref b3);
                float* ah = ga + 4 * h * nr;
                float* bh = gb + 4 * h * nr;
                a0.Store(ah);
                a1.Store(ah + nr);
                a2.Store(ah + 2 * nr);
                a3.Store(ah + 3 * nr);
                (b0 + vshift * a0).Store(bh);
                (b1 + vshift * a1).Store(bh + nr);
                (b2 + vshift * a2).Store(bh + 2 * nr);
                (b3 + vshift * a3).Store(bh + 3 * nr);
            }
        }
    }

    /// <summary>Writes int32 s (0..3) of rows a..d to <c>dst[s · ld + 0..3]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose4x4(Vector128<int> a, Vector128<int> b, Vector128<int> c, Vector128<int> d, int* dst, int ld)
    {
        var fa = a.AsSingle();
        var fb = b.AsSingle();
        var fc = c.AsSingle();
        var fd = d.AsSingle();
        Transpose(ref fa, ref fb, ref fc, ref fd);
        fa.AsInt32().Store(dst);
        fb.AsInt32().Store(dst + ld);
        fc.AsInt32().Store(dst + 2 * ld);
        fd.AsInt32().Store(dst + 3 * ld);
    }

    /// <summary>4 x 4 transpose of 32-bit lanes (SSE2 unpacks or Arm64 zips; bits only, no float arithmetic).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose(ref Vector128<float> a, ref Vector128<float> b, ref Vector128<float> c, ref Vector128<float> d)
    {
        Vector128<long> ab0, ab1, cd0, cd1;
        if (Sse2.IsSupported)
        {
            ab0 = Sse2.UnpackLow(a.AsInt32(), b.AsInt32()).AsInt64();    // a0 b0 a1 b1
            ab1 = Sse2.UnpackHigh(a.AsInt32(), b.AsInt32()).AsInt64();   // a2 b2 a3 b3
            cd0 = Sse2.UnpackLow(c.AsInt32(), d.AsInt32()).AsInt64();
            cd1 = Sse2.UnpackHigh(c.AsInt32(), d.AsInt32()).AsInt64();
            a = Sse2.UnpackLow(ab0, cd0).AsSingle();
            b = Sse2.UnpackHigh(ab0, cd0).AsSingle();
            c = Sse2.UnpackLow(ab1, cd1).AsSingle();
            d = Sse2.UnpackHigh(ab1, cd1).AsSingle();
        }
        else
        {
            ab0 = AdvSimd.Arm64.ZipLow(a.AsInt32(), b.AsInt32()).AsInt64();
            ab1 = AdvSimd.Arm64.ZipHigh(a.AsInt32(), b.AsInt32()).AsInt64();
            cd0 = AdvSimd.Arm64.ZipLow(c.AsInt32(), d.AsInt32()).AsInt64();
            cd1 = AdvSimd.Arm64.ZipHigh(c.AsInt32(), d.AsInt32()).AsInt64();
            a = AdvSimd.Arm64.ZipLow(ab0, cd0).AsSingle();
            b = AdvSimd.Arm64.ZipHigh(ab0, cd0).AsSingle();
            c = AdvSimd.Arm64.ZipLow(ab1, cd1).AsSingle();
            d = AdvSimd.Arm64.ZipHigh(ab1, cd1).AsSingle();
        }
    }

    /// <summary>Writes int32 s (0..7) of rows a..d to <c>dst[s · ld + 0..3]</c> (AVX2 in-lane unpacks: lane halves are steps 0-3 and 4-7).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose4x8(Vector256<int> a, Vector256<int> b, Vector256<int> c, Vector256<int> d, int* dst, int ld)
    {
        var ab0 = Avx2.UnpackLow(a, b).AsInt64();    // a0 b0 a1 b1 | a4 b4 a5 b5
        var ab1 = Avx2.UnpackHigh(a, b).AsInt64();   // a2 b2 a3 b3 | a6 b6 a7 b7
        var cd0 = Avx2.UnpackLow(c, d).AsInt64();
        var cd1 = Avx2.UnpackHigh(c, d).AsInt64();
        var s04 = Avx2.UnpackLow(ab0, cd0).AsInt32();
        var s15 = Avx2.UnpackHigh(ab0, cd0).AsInt32();
        var s26 = Avx2.UnpackLow(ab1, cd1).AsInt32();
        var s37 = Avx2.UnpackHigh(ab1, cd1).AsInt32();
        s04.GetLower().Store(dst);
        s15.GetLower().Store(dst + ld);
        s26.GetLower().Store(dst + 2 * ld);
        s37.GetLower().Store(dst + 3 * ld);
        s04.GetUpper().Store(dst + 4 * ld);
        s15.GetUpper().Store(dst + 5 * ld);
        s26.GetUpper().Store(dst + 6 * ld);
        s37.GetUpper().Store(dst + 7 * ld);
    }
}
