namespace Sharplight.Cpu;

// Bit-exact ports of ggml's quantize_row_q2_K_ref and quantize_row_q3_K_ref (ggml-quants.c).
internal static unsafe partial class Quant
{
    /// <summary>Q2_K block: { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin }.</summary>
    private static void QuantizeQ2_K(float* x, byte* dst)
    {
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[16];
        float* weights = stackalloc float[16];
        float* mins = stackalloc float[16];
        float* scales = stackalloc float[16];
        const float q4scale = 15f;
        float maxScale = 0;
        float maxMin = 0;
        for (int j = 0; j < 16; ++j)
        {
            for (int l = 0; l < 16; ++l)
            {
                weights[l] = MathF.Abs(x[16 * j + l]);
            }

            scales[j] = MakeQkx2QuantsMad(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], laux, -0.5f, 0.1f, 15, true);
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

        byte* sc = dst;
        if (maxScale > 0)
        {
            float iscale = q4scale / maxScale;
            for (int j = 0; j < 16; ++j)
            {
                int l = NearestInt(iscale * scales[j]);
                sc[j] = (byte)l;
            }

            *(ushort*)(dst + 80) = Simd.FloatToHalf(maxScale / q4scale);
        }
        else
        {
            for (int j = 0; j < 16; ++j)
            {
                sc[j] = 0;
            }

            *(ushort*)(dst + 80) = Simd.FloatToHalf(0f);
        }

        if (maxMin > 0)
        {
            float iscale = q4scale / maxMin;
            for (int j = 0; j < 16; ++j)
            {
                int l = NearestInt(iscale * mins[j]);
                sc[j] |= (byte)(l << 4);
            }

            *(ushort*)(dst + 82) = Simd.FloatToHalf(maxMin / q4scale);
        }
        else
        {
            *(ushort*)(dst + 82) = Simd.FloatToHalf(0f);
        }

        Q2KFinish(x, dst, L);
    }

    /// <summary>Shared tail of the Q2_K quantizers: requantizes against the stored f16 d / dmin and packs the 2-bit codes.</summary>
    private static void Q2KFinish(float* x, byte* dst, byte* L)
    {
        byte* sc = dst;
        float dAll = HalfBitsToFloat(*(ushort*)(dst + 80));
        float dminAll = HalfBitsToFloat(*(ushort*)(dst + 82));
        for (int j = 0; j < 16; ++j)
        {
            float d = dAll * (sc[j] & 0xF);
            if (d == 0f)
            {
                continue;
            }

            float dm = dminAll * (sc[j] >> 4);
            for (int ii = 0; ii < 16; ++ii)
            {
                int l = NearestInt((x[16 * j + ii] + dm) / d);
                l = Math.Max(0, Math.Min(3, l));
                L[16 * j + ii] = (byte)l;
            }
        }

        for (int j = 0; j < 256; j += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                dst[16 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }
    }

    /// <summary>ggml's make_qkx2_quants including the use_mad switch.</summary>
    private static float MakeQkx2QuantsMad(int n, int nmax, float* x, float* weights, byte* L, float* theMin, byte* Laux, float rmin, float rdelta, int nstep, bool useMad)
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

    /// <summary>ggml's make_q3_quants.</summary>
    private static float MakeQ3QuantsRef(int n, int nmax, float* x, sbyte* L, bool doRmse)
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
        if (doRmse)
        {
            float sumlx = 0;
            float suml2 = 0;
            for (int i = 0; i < n; ++i)
            {
                int l = NearestInt(iscale * x[i]);
                l = Math.Max(-nmax, Math.Min(nmax - 1, l));
                L[i] = (sbyte)l;
                float w = x[i] * x[i];
                sumlx += w * x[i] * l;
                suml2 += w * l * l;
            }

            for (int itry = 0; itry < 5; ++itry)
            {
                int nChanged = 0;
                for (int i = 0; i < n; ++i)
                {
                    float w = x[i] * x[i];
                    float slx = sumlx - w * x[i] * L[i];
                    if (slx > 0)
                    {
                        float sl2 = suml2 - w * L[i] * L[i];
                        int newL = NearestInt(x[i] * sl2 / slx);
                        newL = Math.Max(-nmax, Math.Min(nmax - 1, newL));
                        if (newL != L[i])
                        {
                            slx += w * x[i] * newL;
                            sl2 += w * newL * newL;
                            if (sl2 > 0 && slx * slx * suml2 > sumlx * sumlx * sl2)
                            {
                                L[i] = (sbyte)newL;
                                sumlx = slx;
                                suml2 = sl2;
                                ++nChanged;
                            }
                        }
                    }
                }

                if (nChanged == 0)
                {
                    break;
                }
            }

            for (int i = 0; i < n; ++i)
            {
                L[i] = (sbyte)(L[i] + nmax);
            }

            return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
        }

        for (int i = 0; i < n; ++i)
        {
            int l = NearestInt(iscale * x[i]);
            l = Math.Max(-nmax, Math.Min(nmax - 1, l));
            L[i] = (sbyte)(l + nmax);
        }

        return 1 / iscale;
    }

    /// <summary>Q3_K block: { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }.</summary>
    private static void QuantizeQ3_K(float* x, byte* dst)
    {
        sbyte* L = stackalloc sbyte[256];
        float* scales = stackalloc float[16];
        float maxScale = 0;
        float amax = 0;
        for (int j = 0; j < 16; ++j)
        {
            scales[j] = MakeQ3QuantsRef(16, 4, x + 16 * j, L + 16 * j, true);
            float scale = MathF.Abs(scales[j]);
            if (scale > amax)
            {
                amax = scale;
                maxScale = scales[j];
            }
        }

        byte* sc = dst + 96;
        new Span<byte>(sc, 12).Clear();
        if (maxScale != 0f)
        {
            float iscale = -32f / maxScale;
            for (int j = 0; j < 16; ++j)
            {
                sbyte l = (sbyte)NearestInt(iscale * scales[j]);
                l = (sbyte)(Math.Max(-32, Math.Min(31, (int)l)) + 32);
                if (j < 8)
                {
                    sc[j] = (byte)(l & 0xF);
                }
                else
                {
                    sc[j - 8] |= (byte)((l & 0xF) << 4);
                }

                l >>= 4;
                sc[j % 4 + 8] |= (byte)(l << (2 * (j / 4)));
            }

            *(ushort*)(dst + 108) = Simd.FloatToHalf(1 / iscale);
        }
        else
        {
            *(ushort*)(dst + 108) = Simd.FloatToHalf(0f);
        }

        Q3KFinish(x, dst, L);
    }

    /// <summary>Shared tail of the Q3_K quantizers: requantizes against the stored scales and d, then packs hmask and qs.</summary>
    private static void Q3KFinish(float* x, byte* dst, sbyte* L)
    {
        byte* sc = dst + 96;
        float dAll = HalfBitsToFloat(*(ushort*)(dst + 108));
        for (int j = 0; j < 16; ++j)
        {
            sbyte s = (sbyte)(j < 8 ? sc[j] & 0xF : sc[j - 8] >> 4);
            s = (sbyte)((s | (((sc[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32);
            float d = dAll * s;
            if (d == 0f)
            {
                continue;
            }

            for (int ii = 0; ii < 16; ++ii)
            {
                int l = NearestInt(x[16 * j + ii] / d);
                l = Math.Max(-4, Math.Min(3, l));
                L[16 * j + ii] = (sbyte)(l + 4);
            }
        }

        new Span<byte>(dst, 32).Clear();
        int m = 0;
        byte hm = 1;
        for (int j = 0; j < 256; ++j)
        {
            if (L[j] > 3)
            {
                dst[m] |= hm;
                L[j] -= 4;
            }

            if (++m == 32)
            {
                m = 0;
                hm <<= 1;
            }
        }

        for (int j = 0; j < 256; j += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                dst[32 + j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }
    }
}
