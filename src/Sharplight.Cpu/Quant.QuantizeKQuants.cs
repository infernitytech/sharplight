using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's reference quantizers (ggml-quants.c: quantize_row_q4_1_ref, q5_0, q5_1, q4_K, q5_K, q6_K) and the helpers
// the other encoders share (Quant.QuantizeLowBit.cs, Quant.QuantizeImportance.cs). The float
// arithmetic keeps ggml's operation order and is never fused, so the output matches ggml byte for byte.
internal static unsafe partial class Quant
{
    private const float GroupMaxEps = 1e-15f;

    /// <summary>ggml's nearest_int: rounds to nearest even through the 1.5 * 2^23 magic number (|v| must be at most 4194303).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int NearestInt(float v)
    {
        float val = v + 12582912f;
        return (BitConverter.SingleToInt32Bits(val) & 0x007fffff) - 0x00400000;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HalfBitsToFloat(ushort h) => (float)BitConverter.UInt16BitsToHalf(h);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ4_1(float* x, byte* dst)
    {
        float min = float.MaxValue;
        float max = -float.MaxValue;
        for (int j = 0; j < 32; j++)
        {
            float v = x[j];
            if (v < min)
            {
                min = v;
            }

            if (v > max)
            {
                max = v;
            }
        }

        float d = (max - min) / 15;
        float id = d != 0f ? 1.0f / d : 0.0f;
        *(ushort*)dst = Simd.FloatToHalf(d);
        *(ushort*)(dst + 2) = Simd.FloatToHalf(min);
        byte* q = dst + 4;
        for (int j = 0; j < 16; j++)
        {
            float x0 = (x[j] - min) * id;
            float x1 = (x[16 + j] - min) * id;
            int xi0 = Math.Min(15, (int)(sbyte)(x0 + 0.5f));
            int xi1 = Math.Min(15, (int)(sbyte)(x1 + 0.5f));
            q[j] = (byte)(xi0 | (xi1 << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ5_0(float* x, byte* dst)
    {
        float amax = 0f;
        float max = 0f;
        for (int j = 0; j < 32; j++)
        {
            float v = x[j];
            if (amax < MathF.Abs(v))
            {
                amax = MathF.Abs(v);
                max = v;
            }
        }

        float d = max / -16;
        float id = d != 0f ? 1.0f / d : 0.0f;
        *(ushort*)dst = Simd.FloatToHalf(d);
        uint qh = 0;
        byte* q = dst + 6;
        for (int j = 0; j < 16; j++)
        {
            float x0 = x[j] * id;
            float x1 = x[16 + j] * id;
            uint xi0 = (byte)Math.Min(31, (int)(sbyte)(x0 + 16.5f));
            uint xi1 = (byte)Math.Min(31, (int)(sbyte)(x1 + 16.5f));
            q[j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
            qh |= ((xi0 & 0x10u) >> 4) << j;
            qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
        }

        Unsafe.WriteUnaligned(dst + 2, qh);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ5_1(float* x, byte* dst)
    {
        float min = float.MaxValue;
        float max = -float.MaxValue;
        for (int j = 0; j < 32; j++)
        {
            float v = x[j];
            if (v < min)
            {
                min = v;
            }

            if (v > max)
            {
                max = v;
            }
        }

        float d = (max - min) / 31;
        float id = d != 0f ? 1.0f / d : 0.0f;
        *(ushort*)dst = Simd.FloatToHalf(d);
        *(ushort*)(dst + 2) = Simd.FloatToHalf(min);
        uint qh = 0;
        byte* q = dst + 8;
        for (int j = 0; j < 16; j++)
        {
            float x0 = (x[j] - min) * id;
            float x1 = (x[16 + j] - min) * id;
            uint xi0 = (byte)(int)(x0 + 0.5f);
            uint xi1 = (byte)(int)(x1 + 0.5f);
            q[j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
            qh |= ((xi0 & 0x10u) >> 4) << j;
            qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
        }

        Unsafe.WriteUnaligned(dst + 4, qh);
    }

    /// <summary>
    /// ggml's make_qx_quants for rmse_type 1: weights <paramref name="qw"/>, or x^2 when it is null; L receives the codes biased by nmax.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MakeQxQuants(int n, int nmax, float* x, sbyte* L, float* qw)
    {
        float max = 0;
        float amax = 0;
        for (int i = 0; i < n; ++i)
        {
            float ax = MathF.Abs(x[i]);
            if (ax > amax)
            {
                amax = ax;
                max = x[i];
            }
        }

        if (amax < GroupMaxEps)
        {
            for (int i = 0; i < n; ++i)
            {
                L[i] = 0;
            }

            return 0f;
        }

        float iscale = -nmax / max;
        float sumlx = 0;
        float suml2 = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * x[i]);
            l = Math.Max(-nmax, Math.Min(nmax - 1, l));
            L[i] = (sbyte)(l + nmax);
            float w = qw != null ? qw[i] : x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }

        float scale = suml2 != 0f ? sumlx / suml2 : 0.0f;
        float best = scale * sumlx;
        for (int iS = -9; iS <= 9; ++iS)
        {
            if (iS == 0)
            {
                continue;
            }

            iscale = -(nmax + 0.1f * iS) / max;
            sumlx = 0;
            suml2 = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = NearestInt(iscale * x[i]);
                l = Math.Max(-nmax, Math.Min(nmax - 1, l));
                float w = qw != null ? qw[i] : x[i] * x[i];
                sumlx += w * x[i] * l;
                suml2 += w * l * l;
            }

            if (suml2 > 0 && sumlx * sumlx > best * suml2)
            {
                for (int i = 0; i < n; ++i)
                {
                    int l = NearestInt(iscale * x[i]);
                    L[i] = (sbyte)(nmax + Math.Max(-nmax, Math.Min(nmax - 1, l)));
                }

                scale = sumlx / suml2;
                best = scale * sumlx;
            }
        }

        return scale;
    }

    /// <summary>
    /// ggml's make_qkx2_quants: the best scale and minimum for n values, with codes in 0..nmax in L; the error is weighted squared
    /// (or absolute with <paramref name="useMad"/>) difference.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MakeQkx2Quants(int n, int nmax, float* x, float* weights, byte* L, float* theMin, byte* Laux, float rmin, float rdelta, int nstep,
        bool useMad)
    {
        float min = x[0];
        float max = x[0];
        float sumW = weights[0];
        float sumX = sumW * x[0];
        for (int i = 1; i < n; ++i)
        {
            if (x[i] < min)
            {
                min = x[i];
            }

            if (x[i] > max)
            {
                max = x[i];
            }

            float w = weights[i];
            sumW += w;
            sumX += w * x[i];
        }

        if (min > 0)
        {
            min = 0;
        }

        if (max == min)
        {
            for (int i = 0; i < n; ++i)
            {
                L[i] = 0;
            }

            *theMin = -min;
            return 0f;
        }

        float iscale = nmax / (max - min);
        float scale = 1 / iscale;
        float bestError = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * (x[i] - min));
            L[i] = (byte)Math.Max(0, Math.Min(nmax, l));
            float diff = scale * L[i] + min - x[i];
            diff = useMad ? MathF.Abs(diff) : diff * diff;
            float w = weights[i];
            bestError += w * diff;
        }

        if (nstep < 1)
        {
            *theMin = -min;
            return scale;
        }

        for (int iS = 0; iS <= nstep; ++iS)
        {
            iscale = (rmin + rdelta * iS + nmax) / (max - min);
            float sumL = 0;
            float sumL2 = 0;
            float sumXl = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = NearestInt(iscale * (x[i] - min));
                l = Math.Max(0, Math.Min(nmax, l));
                Laux[i] = (byte)l;
                float w = weights[i];
                sumL += w * l;
                sumL2 += w * l * l;
                sumXl += w * l * x[i];
            }

            float dd = sumW * sumL2 - sumL * sumL;
            if (dd > 0)
            {
                float thisScale = (sumW * sumXl - sumX * sumL) / dd;
                float thisMin = (sumL2 * sumX - sumL * sumXl) / dd;
                if (thisMin > 0)
                {
                    thisMin = 0;
                    thisScale = sumXl / sumL2;
                }

                float curError = 0;
                for (int i = 0; i < n; ++i)
                {
                    float diff = thisScale * Laux[i] + thisMin - x[i];
                    diff = useMad ? MathF.Abs(diff) : diff * diff;
                    float w = weights[i];
                    curError += w * diff;
                }

                if (curError < bestError)
                {
                    for (int i = 0; i < n; ++i)
                    {
                        L[i] = Laux[i];
                    }

                    bestError = curError;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }

        *theMin = -min;
        return scale;
    }

    /// <summary>
    /// The shared front half of ggml's quantize_row_q4_K_ref / q5_K_ref: finds the 8 sub-block scales and minimums (nmax 15 / 31),
    /// packs them as 6-bit values into the 12 scale bytes at dst + 4, stores d and dmin (f16) and fills L with the final codes.
    /// </summary>
    private static void QuantizeKScalesMins(float* x, byte* dst, byte* L, int nmax, float rmin, int nstep)
    {
        byte* laux = stackalloc byte[32];
        float* weights = stackalloc float[32];
        float* mins = stackalloc float[8];
        float* scales = stackalloc float[8];
        float maxScale = 0;
        float maxMin = 0;
        for (int j = 0; j < 8; ++j)
        {
            float sumX2 = 0;
            for (int l = 0; l < 32; ++l)
            {
                sumX2 += x[32 * j + l] * x[32 * j + l];
            }

            float avX = MathF.Sqrt(sumX2 / 32);
            for (int l = 0; l < 32; ++l)
            {
                weights[l] = avX + MathF.Abs(x[32 * j + l]);
            }

            scales[j] = MakeQkx2Quants(32, nmax, x + 32 * j, weights, L + 32 * j, &mins[j], laux, rmin, 0.1f, nstep, false);
            float scale = scales[j];
            if (scale > maxScale)
            {
                maxScale = scale;
            }

            float min = mins[j];
            if (min > maxMin)
            {
                maxMin = min;
            }
        }

        float invScale = maxScale > 0 ? 63f / maxScale : 0f;
        float invMin = maxMin > 0 ? 63f / maxMin : 0f;
        byte* sc = dst + 4;
        for (int j = 0; j < 8; ++j)
        {
            byte ls = (byte)NearestInt(invScale * scales[j]);
            byte lm = (byte)NearestInt(invMin * mins[j]);
            ls = Math.Min((byte)63, ls);
            lm = Math.Min((byte)63, lm);
            SetScaleMinK4(j, sc, ls, lm);
        }

        *(ushort*)dst = Simd.FloatToHalf(maxScale / 63f);
        *(ushort*)(dst + 2) = Simd.FloatToHalf(maxMin / 63f);
        RequantizeK4Codes(x, dst, L, nmax);
    }

    /// <summary>Packs sub-block j's 6-bit scale and minimum into the 12 scale bytes (the inverse of get_scale_min_k4).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SetScaleMinK4(int j, byte* sc, byte ls, byte lm)
    {
        if (j < 4)
        {
            sc[j] = ls;
            sc[j + 4] = lm;
        }
        else
        {
            sc[j + 4] = (byte)((ls & 0xF) | ((lm & 0xF) << 4));
            sc[j - 4] |= (byte)((ls >> 4) << 6);
            sc[j - 0] |= (byte)((lm >> 4) << 6);
        }
    }

    /// <summary>The q4_K / q5_K tail: recomputes the codes in L (0..nmax) from the stored f16 d, dmin and 6-bit scales and minimums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RequantizeK4Codes(float* x, byte* dst, byte* L, int nmax)
    {
        ushort dh = *(ushort*)dst;
        ushort mh = *(ushort*)(dst + 2);
        byte* sc = dst + 4;
        for (int j = 0; j < 8; ++j)
        {
            GetScaleMinK4(j, sc, out byte s, out byte m);
            float d = HalfBitsToFloat(dh) * s;
            if (d == 0f)
            {
                continue;
            }

            float dm = HalfBitsToFloat(mh) * m;
            for (int ii = 0; ii < 32; ++ii)
            {
                int l = NearestInt((x[32 * j + ii] + dm) / d);
                l = Math.Max(0, Math.Min(nmax, l));
                L[32 * j + ii] = (byte)l;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
        }
    }

    /// <summary>Q4_K block: { f16 d; f16 dmin; u8 scales[12]; u8 qs[128] }.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ4_K(float* x, byte* dst)
    {
        byte* L = stackalloc byte[256];
        QuantizeKScalesMins(x, dst, L, 15, -1f, 20);
        PackQ4KCodes(dst, L);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ4KCodes(byte* dst, byte* L)
    {
        byte* q = dst + 16;
        for (int j = 0; j < 256; j += 64)
        {
            for (int l = 0; l < 32; ++l)
            {
                q[l] = (byte)(L[j + l] | (L[j + l + 32] << 4));
            }

            q += 32;
        }
    }

    /// <summary>Q5_K block: { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ5_K(float* x, byte* dst)
    {
        byte* L = stackalloc byte[256];
        QuantizeKScalesMins(x, dst, L, 31, -0.5f, 15);
        PackQ5KCodes(dst, L);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ5KCodes(byte* dst, byte* L)
    {
        byte* qh = dst + 16;
        byte* ql = dst + 48;
        new Span<byte>(qh, 32).Clear();
        byte m1 = 1;
        byte m2 = 2;
        for (int n = 0; n < 256; n += 64)
        {
            for (int j = 0; j < 32; ++j)
            {
                int l1 = L[n + j];
                if (l1 > 15)
                {
                    l1 -= 16;
                    qh[j] |= m1;
                }

                int l2 = L[n + j + 32];
                if (l2 > 15)
                {
                    l2 -= 16;
                    qh[j] |= m2;
                }

                ql[j] = (byte)(l1 | (l2 << 4));
            }

            m1 <<= 2;
            m2 <<= 2;
            ql += 32;
        }
    }

    /// <summary>
    /// Q6_K block: { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d }. With <paramref name="qw"/> (the block's 256 importance weights) this is
    /// ggml's quantize_row_q6_K_impl, which only swaps the x^2 weights of make_qx_quants for them.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ6_K(float* x, byte* dst, float* qw)
    {
        sbyte* L = stackalloc sbyte[256];
        float* scales = stackalloc float[16];
        float maxScale = 0;
        float maxAbsScale = 0;
        for (int ib = 0; ib < 16; ++ib)
        {
            float scale = MakeQxQuants(16, 32, x + 16 * ib, L + 16 * ib, qw != null ? qw + 16 * ib : null);
            scales[ib] = scale;
            float absScale = MathF.Abs(scale);
            if (absScale > maxAbsScale)
            {
                maxAbsScale = absScale;
                maxScale = scale;
            }
        }

        if (maxAbsScale < GroupMaxEps)
        {
            new Span<byte>(dst, 210).Clear();
            return;
        }

        float iscale = -128f / maxScale;
        ushort dh = Simd.FloatToHalf(1 / iscale);
        *(ushort*)(dst + 208) = dh;
        sbyte* sc = (sbyte*)(dst + 192);
        for (int ib = 0; ib < 16; ++ib)
        {
            sc[ib] = (sbyte)Math.Min(127, NearestInt(iscale * scales[ib]));
        }

        for (int j = 0; j < 16; ++j)
        {
            float d = HalfBitsToFloat(dh) * sc[j];
            if (d == 0f)
            {
                continue;
            }

            for (int ii = 0; ii < 16; ++ii)
            {
                int l = NearestInt(x[16 * j + ii] / d);
                l = Math.Max(-32, Math.Min(31, l));
                L[16 * j + ii] = (sbyte)(l + 32);
            }
        }

        byte* ql = dst;
        byte* qh = dst + 128;
        for (int j = 0; j < 256; j += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                int q1 = L[j + l + 0] & 0xF;
                int q2 = L[j + l + 32] & 0xF;
                int q3 = L[j + l + 64] & 0xF;
                int q4 = L[j + l + 96] & 0xF;
                ql[l + 0] = (byte)(q1 | (q3 << 4));
                ql[l + 32] = (byte)(q2 | (q4 << 4));
                qh[l] = (byte)((L[j + l] >> 4) | ((L[j + l + 32] >> 4) << 2) | ((L[j + l + 64] >> 4) << 4) | ((L[j + l + 96] >> 4) << 6));
            }

            ql += 64;
            qh += 32;
        }
    }
}
