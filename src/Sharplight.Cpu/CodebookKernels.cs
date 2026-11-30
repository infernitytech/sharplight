using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Dot products of one activation row with four rows of a codebook weight (input groups of eight), decoded in registers: the codebook
/// vectors are loaded by code, widened and multiplied at once, so nothing is written and the out-of-order window spans the vector
/// loads of all four rows.
/// </summary>
internal static unsafe class CodebookKernels
{
    /// <summary>
    /// Writes <paramref name="x"/> times 2^s for <see cref="CodebookValues.Half"/> products and returns the factor that makes them plain
    /// products; s is <see cref="CodebookValues.Half.Bias"/> unless that would overflow. Both are powers of two, so nothing is rounded.
    /// </summary>
    public static float ScaleActivations(float* x, float* scaled, long n)
    {
        float max = 0;
        long i = 0;
        if (CpuIsa.Use128)
        {
            var m = Vector128<float>.Zero;
            for (; i + 4 <= n; i += 4)
            {
                m = Vector128.Max(m, Vector128.Abs(Vector128.Load(x + i)));
            }

            max = Math.Max(Math.Max(m[0], m[1]), Math.Max(m[2], m[3]));
        }

        for (; i < n; i++)
        {
            max = Math.Max(max, Math.Abs(x[i]));
        }

        int s = CodebookValues.Half.Bias;
        if (float.IsFinite(max) && max > 0)
        {
            s = Math.Min(s, 126 - MathF.ILogB(max));
        }

        Simd.Scale(x, scaled, MathF.ScaleB(1, s), n);
        return MathF.ScaleB(1, CodebookValues.Half.Bias - s);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Dot4x512<TCodes, TValues>(float* x, in CodebookRows rows, float* res)
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        byte* c0 = (byte*)rows.Codes[0];
        byte* c1 = (byte*)rows.Codes[1];
        byte* c2 = (byte*)rows.Codes[2];
        byte* c3 = (byte*)rows.Codes[3];
        byte* b0 = (byte*)rows.Books[0];
        byte* b1 = (byte*)rows.Books[1];
        byte* b2 = (byte*)rows.Books[2];
        byte* b3 = (byte*)rows.Books[3];
        nint codebooks = rows.Codebooks;
        nint groups = rows.Groups & ~3;
        float* end = x + groups * 8;
        nint bookBytes = rows.BookBytes;
        nuint mask = rows.Mask;
        int shift = rows.EntryShift;
        var s0 = Vector512<float>.Zero;
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        var t0 = s0;
        var t1 = s0;
        var t2 = s0;
        var t3 = s0;
        for (nint c = 0; c < codebooks; c++)
        {
            float* xg = x;
            nint i = c;
            while (xg < end)
            {
                var xv = Vector512.Load(xg);
                var xw = Vector512.Load(xg + 16);
                nint i1 = i + codebooks;
                nint i2 = i1 + codebooks;
                nint i3 = i2 + codebooks;
                s0 = Vector512.FusedMultiplyAdd(xv, TValues.Load512(b0 + (TCodes.Read(c0, i, mask) << shift), b0 + (TCodes.Read(c0, i1, mask) << shift)), s0);
                s1 = Vector512.FusedMultiplyAdd(xv, TValues.Load512(b1 + (TCodes.Read(c1, i, mask) << shift), b1 + (TCodes.Read(c1, i1, mask) << shift)), s1);
                s2 = Vector512.FusedMultiplyAdd(xv, TValues.Load512(b2 + (TCodes.Read(c2, i, mask) << shift), b2 + (TCodes.Read(c2, i1, mask) << shift)), s2);
                s3 = Vector512.FusedMultiplyAdd(xv, TValues.Load512(b3 + (TCodes.Read(c3, i, mask) << shift), b3 + (TCodes.Read(c3, i1, mask) << shift)), s3);
                t0 = Vector512.FusedMultiplyAdd(xw, TValues.Load512(b0 + (TCodes.Read(c0, i2, mask) << shift), b0 + (TCodes.Read(c0, i3, mask) << shift)), t0);
                t1 = Vector512.FusedMultiplyAdd(xw, TValues.Load512(b1 + (TCodes.Read(c1, i2, mask) << shift), b1 + (TCodes.Read(c1, i3, mask) << shift)), t1);
                t2 = Vector512.FusedMultiplyAdd(xw, TValues.Load512(b2 + (TCodes.Read(c2, i2, mask) << shift), b2 + (TCodes.Read(c2, i3, mask) << shift)), t2);
                t3 = Vector512.FusedMultiplyAdd(xw, TValues.Load512(b3 + (TCodes.Read(c3, i2, mask) << shift), b3 + (TCodes.Read(c3, i3, mask) << shift)), t3);
                i = i3 + codebooks;
                xg += 32;
            }

            b0 += bookBytes;
            b1 += bookBytes;
            b2 += bookBytes;
            b3 += bookBytes;
        }

        res[0] = Vector512.Sum(s0 + t0);
        res[1] = Vector512.Sum(s1 + t1);
        res[2] = Vector512.Sum(s2 + t2);
        res[3] = Vector512.Sum(s3 + t3);
        Tail<TCodes, TValues>(x, rows, groups, res);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Dot4x256<TCodes, TValues>(float* x, in CodebookRows rows, float* res)
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        byte* c0 = (byte*)rows.Codes[0];
        byte* c1 = (byte*)rows.Codes[1];
        byte* c2 = (byte*)rows.Codes[2];
        byte* c3 = (byte*)rows.Codes[3];
        byte* b0 = (byte*)rows.Books[0];
        byte* b1 = (byte*)rows.Books[1];
        byte* b2 = (byte*)rows.Books[2];
        byte* b3 = (byte*)rows.Books[3];
        nint codebooks = rows.Codebooks;
        nint groups = rows.Groups & ~1;
        float* end = x + groups * 8;
        nint bookBytes = rows.BookBytes;
        nuint mask = rows.Mask;
        int shift = rows.EntryShift;
        var s0 = Vector256<float>.Zero;
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        var t0 = s0;
        var t1 = s0;
        var t2 = s0;
        var t3 = s0;
        for (nint c = 0; c < codebooks; c++)
        {
            float* xg = x;
            nint i = c;
            while (xg < end)
            {
                var xv = Vector256.Load(xg);
                var xw = Vector256.Load(xg + 8);
                nint i1 = i + codebooks;
                s0 = Vector256.FusedMultiplyAdd(xv, TValues.Load256(b0 + (TCodes.Read(c0, i, mask) << shift)), s0);
                s1 = Vector256.FusedMultiplyAdd(xv, TValues.Load256(b1 + (TCodes.Read(c1, i, mask) << shift)), s1);
                s2 = Vector256.FusedMultiplyAdd(xv, TValues.Load256(b2 + (TCodes.Read(c2, i, mask) << shift)), s2);
                s3 = Vector256.FusedMultiplyAdd(xv, TValues.Load256(b3 + (TCodes.Read(c3, i, mask) << shift)), s3);
                t0 = Vector256.FusedMultiplyAdd(xw, TValues.Load256(b0 + (TCodes.Read(c0, i1, mask) << shift)), t0);
                t1 = Vector256.FusedMultiplyAdd(xw, TValues.Load256(b1 + (TCodes.Read(c1, i1, mask) << shift)), t1);
                t2 = Vector256.FusedMultiplyAdd(xw, TValues.Load256(b2 + (TCodes.Read(c2, i1, mask) << shift)), t2);
                t3 = Vector256.FusedMultiplyAdd(xw, TValues.Load256(b3 + (TCodes.Read(c3, i1, mask) << shift)), t3);
                i = i1 + codebooks;
                xg += 16;
            }

            b0 += bookBytes;
            b1 += bookBytes;
            b2 += bookBytes;
            b3 += bookBytes;
        }

        res[0] = Vector256.Sum(s0 + t0);
        res[1] = Vector256.Sum(s1 + t1);
        res[2] = Vector256.Sum(s2 + t2);
        res[3] = Vector256.Sum(s3 + t3);
        Tail<TCodes, TValues>(x, rows, groups, res);
    }

    /// <summary>The 128-bit form (Arm64, and the v128 tier of x86, where the multiply-adds round twice).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Dot4x128<TCodes, TValues>(float* x, in CodebookRows rows, float* res)
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        byte* c0 = (byte*)rows.Codes[0];
        byte* c1 = (byte*)rows.Codes[1];
        byte* c2 = (byte*)rows.Codes[2];
        byte* c3 = (byte*)rows.Codes[3];
        byte* b0 = (byte*)rows.Books[0];
        byte* b1 = (byte*)rows.Books[1];
        byte* b2 = (byte*)rows.Books[2];
        byte* b3 = (byte*)rows.Books[3];
        nint codebooks = rows.Codebooks;
        float* end = x + rows.Groups * 8;
        nint bookBytes = rows.BookBytes;
        nuint mask = rows.Mask;
        int shift = rows.EntryShift;
        var s0 = Vector128<float>.Zero;
        var s1 = s0;
        var s2 = s0;
        var s3 = s0;
        var t0 = s0;
        var t1 = s0;
        var t2 = s0;
        var t3 = s0;
        for (nint c = 0; c < codebooks; c++)
        {
            float* xg = x;
            nint i = c;
            while (xg < end)
            {
                var xv = Vector128.Load(xg);
                var xw = Vector128.Load(xg + 4);
                var (v, w) = TValues.Load128(b0 + (TCodes.Read(c0, i, mask) << shift));
                s0 = Vector128.MultiplyAddEstimate(xv, v, s0);
                t0 = Vector128.MultiplyAddEstimate(xw, w, t0);
                (v, w) = TValues.Load128(b1 + (TCodes.Read(c1, i, mask) << shift));
                s1 = Vector128.MultiplyAddEstimate(xv, v, s1);
                t1 = Vector128.MultiplyAddEstimate(xw, w, t1);
                (v, w) = TValues.Load128(b2 + (TCodes.Read(c2, i, mask) << shift));
                s2 = Vector128.MultiplyAddEstimate(xv, v, s2);
                t2 = Vector128.MultiplyAddEstimate(xw, w, t2);
                (v, w) = TValues.Load128(b3 + (TCodes.Read(c3, i, mask) << shift));
                s3 = Vector128.MultiplyAddEstimate(xv, v, s3);
                t3 = Vector128.MultiplyAddEstimate(xw, w, t3);
                i += codebooks;
                xg += 8;
            }

            b0 += bookBytes;
            b1 += bookBytes;
            b2 += bookBytes;
            b3 += bookBytes;
        }

        res[0] = Vector128.Sum(s0 + t0);
        res[1] = Vector128.Sum(s1 + t1);
        res[2] = Vector128.Sum(s2 + t2);
        res[3] = Vector128.Sum(s3 + t3);
    }

    /// <summary>
    /// Writes <paramref name="groups"/> input groups from <paramref name="first"/> of row <paramref name="row"/> of the block as f32 values:
    /// the codebook sums, with <see cref="ICodebookValues.Scale"/> applied.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Decode<TCodes, TValues>(in CodebookRows rows, int row, nint first, nint groups, float* dst)
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        byte* codes = (byte*)rows.Codes[row];
        byte* books = (byte*)rows.Books[row];
        nint codebooks = rows.Codebooks;
        nint bookBytes = rows.BookBytes;
        nuint mask = rows.Mask;
        int shift = rows.EntryShift;
        for (nint c = 0; c < codebooks; c++)
        {
            nint i = first * codebooks + c;
            if (CpuIsa.Use256)
            {
                for (nint g = 0; g < groups; g++)
                {
                    var v = TValues.Load256(books + (TCodes.Read(codes, i, mask) << shift));
                    if (TValues.Scale != 1)
                    {
                        v *= TValues.Scale;
                    }

                    if (c > 0)
                    {
                        v += Vector256.Load(dst + g * 8);
                    }

                    v.Store(dst + g * 8);
                    i += codebooks;
                }
            }
            else
            {
                for (nint g = 0; g < groups; g++)
                {
                    var (v, w) = TValues.Load128(books + (TCodes.Read(codes, i, mask) << shift));
                    if (TValues.Scale != 1)
                    {
                        v *= TValues.Scale;
                        w *= TValues.Scale;
                    }

                    if (c > 0)
                    {
                        v += Vector128.Load(dst + g * 8);
                        w += Vector128.Load(dst + g * 8 + 4);
                    }

                    v.Store(dst + g * 8);
                    w.Store(dst + g * 8 + 4);
                    i += codebooks;
                }
            }

            books += bookBytes;
        }
    }

    /// <summary>Adds the groups from <paramref name="first"/> that the unrolled loops leave.</summary>
    private static void Tail<TCodes, TValues>(float* x, in CodebookRows rows, nint first, float* res)
        where TCodes : struct, ICodebookCodes
        where TValues : struct, ICodebookValues
    {
        for (nint g = first; g < rows.Groups; g++)
        {
            var xv = Vector256.Load(x + g * 8);
            for (nint c = 0; c < rows.Codebooks; c++)
            {
                for (int r = 0; r < 4; r++)
                {
                    nuint code = TCodes.Read((byte*)rows.Codes[r], g * rows.Codebooks + c, rows.Mask);
                    res[r] += Vector256.Sum(xv * TValues.Load256((byte*)rows.Books[r] + c * rows.BookBytes + (nint)(code << rows.EntryShift)));
                }
            }
        }
    }
}
