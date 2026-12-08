using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's importance-matrix quantizers (ggml-quants.c: quantize_row_{q4_0,q4_1,q5_0,q5_1,q2_K,q3_K,q4_K,q5_K}_impl
// with quant_weights, plus make_qkx3_quants and make_qp_quants). Each call quantizes one row, because the 32-value formats weigh
// every value by sqrt(sigma2 + x^2) with sigma2 the mean square of the whole row. The float arithmetic keeps ggml's operation order
// and is never fused.
internal static unsafe partial class Quant
{
    /// <summary>
    /// Whether <see cref="QuantizeRow"/> uses a non-null importance vector for the format: every format it encodes except q8_0 and
    /// f8e4m3_b32 (ggml's quantize_q8_0 ignores its quant_weights).
    /// </summary>
    public static bool UsesImportance(WeightFormat f) => CanQuantizeRow(f) && f is not (WeightFormat.Q8_0 or WeightFormat.F8E4M3_B32);

    /// <summary>
    /// The 1-3 bit grid formats (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s, iq1_m): encoded only by <see cref="QuantizeRow"/>, one
    /// row at a time (ggml's quantize_&lt;type&gt;), not by <see cref="Quantize"/> (the KV-cache encoders).
    /// </summary>
    public static bool IsGridFormat(WeightFormat f) => f is WeightFormat.IQ2_XXS or WeightFormat.IQ2_XS or WeightFormat.IQ2_S or
        WeightFormat.IQ3_XXS or WeightFormat.IQ3_S or WeightFormat.IQ1_S or WeightFormat.IQ1_M;

    /// <summary>
    /// Whether <see cref="QuantizeRow"/> encodes the format: those of <see cref="CanQuantize"/> (except f8e4m3, which has no scale: a KV-cache
    /// format only, #1956) and the grid formats.
    /// </summary>
    public static bool CanQuantizeRow(WeightFormat f) => (CanQuantize(f) && f != WeightFormat.F8E4M3) || IsGridFormat(f);

    /// <summary>
    /// Whether ggml's encoder of the format cannot run without importance weights (it asserts on NULL quant_weights): iq2_xxs, iq2_xs and
    /// iq1_s. iq2_s, iq3_xxs, iq3_s and iq1_m fall back to x²-based weights.
    /// </summary>
    public static bool RequiresImportance(WeightFormat f) => f is WeightFormat.IQ2_XXS or WeightFormat.IQ2_XS or WeightFormat.IQ1_S;

    /// <summary>
    /// What llama-quantize writes for one row of <paramref name="count"/> values: ggml's quantize_&lt;type&gt;(src, dst, 1, count,
    /// importance) with <paramref name="importance"/> possibly null. Equal to <see cref="Quantize"/> except for iq4_nl without
    /// importance, where ggml's quantize_iq4_nl searches 16 scales (x² weights) and quantize_row_iq4_nl_ref takes one guess, and for the
    /// grid formats (<see cref="IsGridFormat"/>), which only this method encodes.
    /// </summary>
    /// <exception cref="ArgumentException"><paramref name="importance"/> is null for a format of <see cref="RequiresImportance"/>.</exception>
    public static void QuantizeRow(WeightFormat f, float* src, long count, byte* dst, float* importance)
    {
        if (IsGridFormat(f))
        {
            if (importance == null && RequiresImportance(f))
            {
                throw new ArgumentException($"{f} needs importance weights (ggml's quantize_{f.ToString().ToLowerInvariant()} asserts without them).", nameof(importance));
            }

            switch (f)
            {
                case WeightFormat.IQ2_XXS:
                    QuantizeIq2XxsRow(src, count, dst, importance);
                    break;
                case WeightFormat.IQ2_XS:
                    QuantizeIq2XsRow(src, count, dst, importance);
                    break;
                case WeightFormat.IQ2_S:
                    QuantizeIq2SRow(src, count, dst, importance);
                    break;
                case WeightFormat.IQ3_XXS:
                    QuantizeIq3XxsRow(src, count, dst, importance);
                    break;
                case WeightFormat.IQ3_S:
                    QuantizeIq3SRow(src, count, dst, importance);
                    break;
                case WeightFormat.IQ1_S:
                    QuantizeIq1SRow(src, count, dst, importance);
                    break;
                default:
                    QuantizeIq1MRow(src, count, dst, importance);
                    break;
            }

            return;
        }

        if (f == WeightFormat.IQ4_NL && importance == null)
        {
            byte* codes = stackalloc byte[32];
            new Span<byte>(codes, 32).Clear();
            long blocks = count / 32;
            for (long b = 0; b < blocks; b++, src += 32, dst += 18)
            {
                QuantizeIq4Nl(src, dst, null, 7, codes);
            }

            return;
        }

        Quantize(f, src, count, dst, importance);
    }

    /// <summary>
    /// ggml's quantize_&lt;type&gt;(x, dst, 1, n, qw): one row of <paramref name="n"/> values with one importance weight per value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeRowWithImportance(WeightFormat f, float* x, long n, byte* dst, float* qw)
    {
        int bs = BlockSize(f);
        int bb = BlockBytes(f);
        long blocks = n / bs;
        float sigma2 = 0;
        if (bs == 32)
        {
            float sumX2 = 0;
            for (long j = 0; j < n; ++j)
            {
                sumX2 += x[j] * x[j];
            }

            sigma2 = sumX2 / n;
        }

        byte* iq4Codes = stackalloc byte[32];
        for (long b = 0; b < blocks; b++, x += bs, qw += bs, dst += bb)
        {
            switch (f)
            {
                case WeightFormat.Q4_0:
                    QuantizeQ4_0Weighted(x, dst, qw, sigma2);
                    break;
                case WeightFormat.Q4_1:
                    QuantizeQx_1Weighted(x, dst, qw, sigma2, 15);
                    break;
                case WeightFormat.Q5_0:
                    QuantizeQ5_0Weighted(x, dst, qw, sigma2);
                    break;
                case WeightFormat.Q5_1:
                    QuantizeQx_1Weighted(x, dst, qw, sigma2, 31);
                    break;
                case WeightFormat.Q2_K:
                    QuantizeQ2_KWeighted(x, dst, qw);
                    break;
                case WeightFormat.Q3_K:
                    QuantizeQ3_KWeighted(x, dst, qw);
                    break;
                case WeightFormat.Q4_K:
                    QuantizeQx_KWeighted(x, dst, qw, 15);
                    break;
                case WeightFormat.Q5_K:
                    QuantizeQx_KWeighted(x, dst, qw, 31);
                    break;
                case WeightFormat.Q6_K:
                    QuantizeQ6_K(x, dst, qw);
                    break;
                case WeightFormat.IQ4_NL:
                    QuantizeIq4Nl(x, dst, qw, 7, iq4Codes);
                    break;
                default:
                    QuantizeIq4Xs(x, dst, qw);
                    break;
            }
        }
    }

    /// <summary>The 32 weights qw[j] * sqrt(sigma2 + x[j]^2) of the 32-value formats' importance path.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ImportanceWeights(float* x, float* qw, float sigma2, float* weight, int n)
    {
        for (int j = 0; j < n; ++j)
        {
            weight[j] = qw[j] * MathF.Sqrt(sigma2 + x[j] * x[j]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ4_0Weighted(float* x, byte* dst, float* qw, float sigma2)
    {
        float* weight = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        ImportanceWeights(x, qw, sigma2, weight, 32);
        float d = MakeQxQuants(32, 8, x, L, weight);
        *(ushort*)dst = Simd.FloatToHalf(d);
        byte* q = dst + 2;
        for (int j = 0; j < 16; ++j)
        {
            q[j] = (byte)((byte)L[j] | ((byte)L[j + 16] << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ5_0Weighted(float* x, byte* dst, float* qw, float sigma2)
    {
        float* weight = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        ImportanceWeights(x, qw, sigma2, weight, 32);
        float d = MakeQxQuants(32, 16, x, L, weight);
        *(ushort*)dst = Simd.FloatToHalf(d);
        Unsafe.WriteUnaligned(dst + 2, PackQ5Codes(dst + 6, (byte*)L));
    }

    /// <summary>q4_1 (nmax 15) and q5_1 (nmax 31): scale and minimum from make_qkx3_quants, codes not requantized after f16 rounding.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQx_1Weighted(float* x, byte* dst, float* qw, float sigma2, int nmax)
    {
        float* weight = stackalloc float[32];
        byte* L = stackalloc byte[32];
        byte* laux = stackalloc byte[32];
        ImportanceWeights(x, qw, sigma2, weight, 32);
        float min;
        float d = MakeQkx3Quants(32, nmax, x, weight, L, &min, laux, -0.9f, 0.05f, 36);
        *(ushort*)dst = Simd.FloatToHalf(d);
        *(ushort*)(dst + 2) = Simd.FloatToHalf(-min);
        if (nmax == 15)
        {
            for (int j = 0; j < 16; ++j)
            {
                dst[4 + j] = (byte)(L[j] | (L[j + 16] << 4));
            }

            return;
        }

        Unsafe.WriteUnaligned(dst + 4, PackQ5Codes(dst + 8, L));
    }

    /// <summary>Packs 32 five-bit codes: the low nibbles into qs (16 bytes), the fifth bits into the returned qh word.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static uint PackQ5Codes(byte* qs, byte* L)
    {
        uint qh = 0;
        for (int j = 0; j < 16; ++j)
        {
            uint xi0 = L[j];
            uint xi1 = L[j + 16];
            qs[j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
            qh |= ((xi0 & 0x10u) >> 4) << j;
            qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
        }

        return qh;
    }

    /// <summary>The 256-value formats' importance weights: qw[l] * sqrt(sigma2 + x[l]^2) over n values, and their sum.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float SubBlockWeights(float* x, float* qw, float sigma2, float* weight, int n)
    {
        ImportanceWeights(x, qw, sigma2, weight, n);
        float sumW = 0;
        for (int l = 0; l < n; ++l)
        {
            sumW += weight[l];
        }

        return sumW;
    }

    /// <summary>The sum of squares of a 256-value super-block.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float SumSquares256(float* x)
    {
        float sumX2 = 0;
        for (int j = 0; j < 256; ++j)
        {
            sumX2 += x[j] * x[j];
        }

        return sumX2;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ2_KWeighted(float* x, byte* dst, float* qw)
    {
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[16];
        float* mins = stackalloc float[16];
        float* scales = stackalloc float[16];
        float* sw = stackalloc float[16];
        float* weight = stackalloc float[16];
        byte* ls = stackalloc byte[16];
        byte* lm = stackalloc byte[16];
        float sigma2 = SumSquares256(x) / 256;
        for (int j = 0; j < 16; ++j)
        {
            sw[j] = SubBlockWeights(x + 16 * j, qw + 16 * j, sigma2, weight, 16);
            scales[j] = MakeQkx3Quants(16, 3, x + 16 * j, weight, L + 16 * j, &mins[j], laux, -0.9f, 0.05f, 36);
        }

        float dm = MakeQpQuants(16, 15, scales, ls, sw);
        float mm = MakeQpQuants(16, 15, mins, lm, sw);
        ushort dh = Simd.FloatToHalf(dm);
        ushort mh = Simd.FloatToHalf(mm);
        *(ushort*)(dst + 80) = dh;
        *(ushort*)(dst + 82) = mh;
        for (int j = 0; j < 16; ++j)
        {
            dst[j] = (byte)(ls[j] | (lm[j] << 4));
        }

        RequantizeQ2KCodes(x, dst, L, HalfBitsToFloat(dh), HalfBitsToFloat(mh));
        PackQ2KCodes(dst + 16, L);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ3_KWeighted(float* x, byte* dst, float* qw)
    {
        sbyte* L = stackalloc sbyte[256];
        float* scales = stackalloc float[16];
        float* weight = stackalloc float[16];
        float* sw = stackalloc float[16];
        sbyte* ls = stackalloc sbyte[16];
        float sigma2 = 2 * SumSquares256(x) / 256;
        for (int j = 0; j < 16; ++j)
        {
            sw[j] = SubBlockWeights(x + 16 * j, qw + 16 * j, sigma2, weight, 16);
            scales[j] = MakeQxQuants(16, 4, x + 16 * j, L + 16 * j, weight);
        }

        byte* sc = dst + 96;
        new Span<byte>(sc, 12).Clear();
        float dBlock = MakeQxQuants(16, 32, scales, ls, sw);
        for (int j = 0; j < 16; ++j)
        {
            SetScaleQ3K(j, sc, ls[j]);
        }

        *(ushort*)(dst + 108) = Simd.FloatToHalf(dBlock);
        FinishQ3_K(x, dst, L);
    }

    /// <summary>q4_K (nmax 15) and q5_K (nmax 31) with importance weights: make_qkx3_quants per sub-block, make_qp_quants for the 6-bit scales.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQx_KWeighted(float* x, byte* dst, float* qw, int nmax)
    {
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[32];
        byte* ls = stackalloc byte[8];
        byte* lm = stackalloc byte[8];
        float* weight = stackalloc float[32];
        float* sw = stackalloc float[8];
        float* mins = stackalloc float[8];
        float* scales = stackalloc float[8];
        float sigma2 = 2 * SumSquares256(x) / 256;
        for (int j = 0; j < 8; ++j)
        {
            sw[j] = SubBlockWeights(x + 32 * j, qw + 32 * j, sigma2, weight, 32);
            scales[j] = MakeQkx3Quants(32, nmax, x + 32 * j, weight, L + 32 * j, &mins[j], laux, -0.9f, 0.05f, 36);
        }

        float dBlock = MakeQpQuants(8, 63, scales, ls, sw);
        float mBlock = MakeQpQuants(8, 63, mins, lm, sw);
        byte* sc = dst + 4;
        for (int j = 0; j < 8; ++j)
        {
            // q5_K clamps the 6-bit values, q4_K does not (they only exceed 63 when make_qp_quants wraps a negative code).
            byte s = nmax == 31 ? Math.Min((byte)63, ls[j]) : ls[j];
            byte m = nmax == 31 ? Math.Min((byte)63, lm[j]) : lm[j];
            SetScaleMinK4(j, sc, s, m);
        }

        *(ushort*)dst = Simd.FloatToHalf(dBlock);
        *(ushort*)(dst + 2) = Simd.FloatToHalf(mBlock);
        RequantizeK4Codes(x, dst, L, nmax);
        if (nmax == 15)
        {
            PackQ4KCodes(dst, L);
        }
        else
        {
            PackQ5KCodes(dst, L);
        }
    }

    /// <summary>ggml's make_qkx3_quants with weights and use_mad = false: the best scale and minimum (in theMin, negated) for n values.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MakeQkx3Quants(int n, int nmax, float* x, float* weights, byte* L, float* theMin, byte* laux, float rmin, float rdelta, int nstep)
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

        if (max <= min)
        {
            new Span<byte>(L, n).Clear();
            *theMin = -min;
            return 0f;
        }

        float iscale = nmax / (max - min);
        float scale = 1 / iscale;
        float bestMad = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * (x[i] - min));
            L[i] = (byte)Math.Max(0, Math.Min(nmax, l));
            float diff = scale * L[i] + min - x[i];
            diff = diff * diff;
            bestMad += weights[i] * diff;
        }

        for (int iS = 0; iS <= nstep; ++iS)
        {
            iscale = (rmin + rdelta * iS + nmax) / (max - min);
            float sumL = 0;
            float sumL2 = 0;
            float sumXl = 0;
            for (int i = 0; i < n; ++i)
            {
                // min is the best fit so far and can sit at or near max, so v can be inf, NaN or out of nearest_int's range.
                float v = iscale * (x[i] - min);
                int l = v > 0 ? NearestInt(v < nmax ? v : nmax) : 0;
                laux[i] = (byte)l;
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

                float mad = 0;
                for (int i = 0; i < n; ++i)
                {
                    float diff = thisScale * laux[i] + thisMin - x[i];
                    diff = diff * diff;
                    mad += weights[i] * diff;
                }

                if (mad < bestMad)
                {
                    for (int i = 0; i < n; ++i)
                    {
                        L[i] = laux[i];
                    }

                    bestMad = mad;
                    scale = thisScale;
                    min = thisMin;
                }
            }
        }

        *theMin = -min;
        return scale;
    }

    /// <summary>
    /// ggml's make_qp_quants: the scale of n non-negative values (sub-block scales or minimums) with codes 0..nmax in L. Codes are
    /// bytes as in ggml, so a negative code wraps.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MakeQpQuants(int n, int nmax, float* x, byte* L, float* qw)
    {
        float max = 0;
        for (int i = 0; i < n; ++i)
        {
            max = max > x[i] ? max : x[i];
        }

        if (max < GroupMaxEps)
        {
            new Span<byte>(L, n).Clear();
            return 0f;
        }

        float iscale = nmax / max;
        for (int i = 0; i < n; ++i)
        {
            L[i] = (byte)NearestInt(iscale * x[i]);
        }

        float scale = 1 / iscale;
        float bestMse = 0;
        for (int i = 0; i < n; ++i)
        {
            float diff = x[i] - scale * L[i];
            bestMse += qw[i] * diff * diff;
        }

        for (int iS = -4; iS <= 4; ++iS)
        {
            if (iS == 0)
            {
                continue;
            }

            float iscaleIs = (0.1f * iS + nmax) / max;
            float scaleIs = 1 / iscaleIs;
            float mse = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = Math.Min(nmax, NearestInt(iscaleIs * x[i]));
                float diff = x[i] - scaleIs * l;
                mse += qw[i] * diff * diff;
            }

            if (mse < bestMse)
            {
                bestMse = mse;
                iscale = iscaleIs;
            }
        }

        float sumlx = 0;
        float suml2 = 0;
        for (int i = 0; i < n; ++i)
        {
            int l = Math.Min(nmax, NearestInt(iscale * x[i]));
            L[i] = (byte)l;
            float w = qw[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }

        for (int itry = 0; itry < 5; ++itry)
        {
            int changed = 0;
            for (int i = 0; i < n; ++i)
            {
                float w = qw[i];
                float slx = sumlx - w * x[i] * L[i];
                float sl2 = suml2 - w * L[i] * L[i];
                if (slx > 0 && sl2 > 0)
                {
                    int newL = Math.Min(nmax, NearestInt(x[i] * sl2 / slx));
                    if (newL != L[i])
                    {
                        slx += w * x[i] * newL;
                        sl2 += w * newL * newL;
                        if (slx * slx * suml2 > sumlx * sumlx * sl2)
                        {
                            L[i] = (byte)newL;
                            sumlx = slx;
                            suml2 = sl2;
                            ++changed;
                        }
                    }
                }
            }

            if (changed == 0)
            {
                break;
            }
        }

        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }
}
