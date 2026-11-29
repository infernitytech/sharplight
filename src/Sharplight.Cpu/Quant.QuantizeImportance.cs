namespace Sharplight.Cpu;

// Bit-exact ports of ggml's importance-weighted row quantizers (quantize_row_{q2_K,q3_K,q4_K,q5_K,q6_K,q4_0,q4_1,q5_0,q5_1}_impl).
internal static unsafe partial class Quant
{
    /// <summary>One row through ggml's quant_weights path of <paramref name="f"/> (<paramref name="importance"/>: one value per column).</summary>
    private static void QuantizeRowWeighted(WeightFormat f, float* x, long n, byte* dst, float* importance)
    {
        switch (f)
        {
            case WeightFormat.Q2_K:
                for (long i = 0; i < n / 256; i++)
                {
                    WeightedQ2K(x + 256 * i, dst + 84 * i, importance + 256 * i);
                }

                break;
            case WeightFormat.Q3_K:
                for (long i = 0; i < n / 256; i++)
                {
                    WeightedQ3K(x + 256 * i, dst + 110 * i, importance + 256 * i);
                }

                break;
            case WeightFormat.Q4_K:
            case WeightFormat.Q5_K:
                for (long i = 0; i < n / 256; i++)
                {
                    WeightedQ45K(f == WeightFormat.Q5_K, x + 256 * i, dst + (f == WeightFormat.Q5_K ? 176 : 144) * i, importance + 256 * i);
                }

                break;
            case WeightFormat.Q6_K:
                for (long i = 0; i < n / 256; i++)
                {
                    WeightedQ6K(x + 256 * i, dst + 210 * i, importance + 256 * i);
                }

                break;
            case WeightFormat.Q4_0:
            case WeightFormat.Q4_1:
            case WeightFormat.Q5_0:
            case WeightFormat.Q5_1:
                WeightedLegacy(f, x, n, dst, importance);
                break;
            default:
                throw new NotSupportedException($"No importance-weighted quantizer for {f}.");
        }
    }

    /// <summary>ggml's make_qx_quants for rmse_type 1 with per-value weights qw.</summary>
    private static float MakeQxQuantsW(int n, int nmax, float* x, sbyte* L, float* qw)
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
            float w = qw[i];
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
                float w = qw[i];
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

    /// <summary>ggml's make_qkx3_quants with weights (use_mad = false is the only mode used; useMad is kept for fidelity).</summary>
    private static float MakeQkx3Quants(int n, int nmax, float* x, float* weights, byte* L, float* theMin, byte* Laux, float rmin, float rdelta, int nstep, bool useMad)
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
            for (int i = 0; i < n; ++i)
            {
                L[i] = 0;
            }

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
            diff = useMad ? MathF.Abs(diff) : diff * diff;
            float w = weights[i];
            bestMad += w * diff;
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
                float v = iscale * (x[i] - min);
                int l = v > 0 ? NearestInt(v < nmax ? v : (float)nmax) : 0;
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

                float mad = 0;
                for (int i = 0; i < n; ++i)
                {
                    float diff = thisScale * Laux[i] + thisMin - x[i];
                    diff = useMad ? MathF.Abs(diff) : diff * diff;
                    float w = weights[i];
                    mad += w * diff;
                }

                if (mad < bestMad)
                {
                    for (int i = 0; i < n; ++i)
                    {
                        L[i] = Laux[i];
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

    /// <summary>ggml's make_qp_quants.</summary>
    private static float MakeQpQuants(int n, int nmax, float* x, byte* L, float* quantWeights)
    {
        float max = 0;
        for (int i = 0; i < n; ++i)
        {
            max = max > x[i] ? max : x[i];
        }

        if (max < GroupMaxEps)
        {
            for (int i = 0; i < n; ++i)
            {
                L[i] = 0;
            }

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
            float w = quantWeights[i];
            bestMse += w * diff * diff;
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
                int l = NearestInt(iscaleIs * x[i]);
                l = Math.Min(nmax, l);
                float diff = x[i] - scaleIs * l;
                float w = quantWeights[i];
                mse += w * diff * diff;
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
            int l = NearestInt(iscale * x[i]);
            l = Math.Min(nmax, l);
            L[i] = (byte)l;
            float w = quantWeights[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }

        for (int itry = 0; itry < 5; ++itry)
        {
            int nChanged = 0;
            for (int i = 0; i < n; ++i)
            {
                float w = quantWeights[i];
                float slx = sumlx - w * x[i] * L[i];
                float sl2 = suml2 - w * L[i] * L[i];
                if (slx > 0 && sl2 > 0)
                {
                    int newL = NearestInt(x[i] * sl2 / slx);
                    newL = Math.Min(nmax, newL);
                    if (newL != L[i])
                    {
                        slx += w * x[i] * newL;
                        sl2 += w * newL * newL;
                        if (slx * slx * suml2 > sumlx * sumlx * sl2)
                        {
                            L[i] = (byte)newL;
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

        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }

    /// <summary>quantize_row_q2_K_impl for one super-block.</summary>
    private static void WeightedQ2K(float* x, byte* dst, float* qwBlock)
    {
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[16];
        byte* ls = stackalloc byte[16];
        byte* lm = stackalloc byte[16];
        float* mins = stackalloc float[16];
        float* scales = stackalloc float[16];
        float* sw = stackalloc float[16];
        float* weight = stackalloc float[16];
        for (int j = 0; j < 16; ++j)
        {
            sw[j] = 0;
        }

        float sumx2 = 0;
        for (int j = 0; j < 256; ++j)
        {
            sumx2 += x[j] * x[j];
        }

        float sigma2 = sumx2 / 256;
        for (int j = 0; j < 16; ++j)
        {
            float* qw = qwBlock + 16 * j;
            for (int l = 0; l < 16; ++l)
            {
                weight[l] = qw[l] * MathF.Sqrt(sigma2 + x[16 * j + l] * x[16 * j + l]);
            }

            for (int l = 0; l < 16; ++l)
            {
                sw[j] += weight[l];
            }

            scales[j] = MakeQkx3Quants(16, 3, x + 16 * j, weight, L + 16 * j, &mins[j], laux, -0.9f, 0.05f, 36, false);
        }

        float dm = MakeQpQuants(16, 15, scales, ls, sw);
        float mm = MakeQpQuants(16, 15, mins, lm, sw);
        *(ushort*)(dst + 80) = Simd.FloatToHalf(dm);
        *(ushort*)(dst + 82) = Simd.FloatToHalf(mm);
        for (int j = 0; j < 16; ++j)
        {
            dst[j] = (byte)(ls[j] | (lm[j] << 4));
        }

        Q2KFinish(x, dst, L);
    }

    /// <summary>quantize_row_q3_K_impl for one super-block.</summary>
    private static void WeightedQ3K(float* x, byte* dst, float* qwBlock)
    {
        sbyte* L = stackalloc sbyte[256];
        sbyte* ls = stackalloc sbyte[16];
        float* scales = stackalloc float[16];
        float* weight = stackalloc float[16];
        float* sw = stackalloc float[16];
        float sumx2 = 0;
        for (int j = 0; j < 256; ++j)
        {
            sumx2 += x[j] * x[j];
        }

        float sigma2 = 2 * sumx2 / 256;
        for (int j = 0; j < 16; ++j)
        {
            float* qw = qwBlock + 16 * j;
            for (int l = 0; l < 16; ++l)
            {
                weight[l] = qw[l] * MathF.Sqrt(sigma2 + x[16 * j + l] * x[16 * j + l]);
            }

            float sumw = 0;
            for (int l = 0; l < 16; ++l)
            {
                sumw += weight[l];
            }

            sw[j] = sumw;
            scales[j] = MakeQxQuantsW(16, 4, x + 16 * j, L + 16 * j, weight);
        }

        byte* sc = dst + 96;
        new Span<byte>(sc, 12).Clear();
        float dBlock = MakeQxQuantsW(16, 32, scales, ls, sw);
        for (int j = 0; j < 16; ++j)
        {
            int l = ls[j];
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

        *(ushort*)(dst + 108) = Simd.FloatToHalf(dBlock);
        Q3KFinish(x, dst, L);
    }

    /// <summary>quantize_row_q4_K_impl / quantize_row_q5_K_impl for one super-block.</summary>
    private static void WeightedQ45K(bool q5, float* x, byte* dst, float* qwBlock)
    {
        int nmax = q5 ? 31 : 15;
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[32];
        byte* ls = stackalloc byte[8];
        byte* lm = stackalloc byte[8];
        float* weights = stackalloc float[32];
        float* sw = stackalloc float[8];
        float* mins = stackalloc float[8];
        float* scales = stackalloc float[8];
        float sumX2 = 0;
        for (int l = 0; l < 256; ++l)
        {
            sumX2 += x[l] * x[l];
        }

        float sigma2 = 2 * sumX2 / 256;
        for (int j = 0; j < 8; ++j)
        {
            float* qw = qwBlock + 32 * j;
            for (int l = 0; l < 32; ++l)
            {
                weights[l] = qw[l] * MathF.Sqrt(sigma2 + x[32 * j + l] * x[32 * j + l]);
            }

            float sumw = 0;
            for (int l = 0; l < 32; ++l)
            {
                sumw += weights[l];
            }

            sw[j] = sumw;
            scales[j] = MakeQkx3Quants(32, nmax, x + 32 * j, weights, L + 32 * j, &mins[j], laux, -0.9f, 0.05f, 36, false);
        }

        float dBlock = MakeQpQuants(8, 63, scales, ls, sw);
        float mBlock = MakeQpQuants(8, 63, mins, lm, sw);
        byte* sc = dst + 4;
        for (int j = 0; j < 8; ++j)
        {
            byte lsj = ls[j];
            byte lmj = lm[j];
            if (q5)
            {
                lsj = Math.Min((byte)63, lsj);
                lmj = Math.Min((byte)63, lmj);
            }

            if (j < 4)
            {
                sc[j] = lsj;
                sc[j + 4] = lmj;
            }
            else
            {
                sc[j + 4] = (byte)((lsj & 0xF) | ((lmj & 0xF) << 4));
                sc[j - 4] |= (byte)((lsj >> 4) << 6);
                sc[j - 0] |= (byte)((lmj >> 4) << 6);
            }
        }

        ushort dh = Simd.FloatToHalf(dBlock);
        ushort mh = Simd.FloatToHalf(mBlock);
        *(ushort*)dst = dh;
        *(ushort*)(dst + 2) = mh;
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

        if (!q5)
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

            return;
        }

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

    /// <summary>quantize_row_q6_K_impl for one super-block.</summary>
    private static void WeightedQ6K(float* x, byte* dst, float* qwBlock)
    {
        sbyte* L = stackalloc sbyte[256];
        float* scales = stackalloc float[16];
        float maxScale = 0;
        float maxAbsScale = 0;
        for (int ib = 0; ib < 16; ++ib)
        {
            float scale = MakeQxQuantsW(16, 32, x + 16 * ib, L + 16 * ib, qwBlock + 16 * ib);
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

    /// <summary>quantize_row_q{4_0,4_1,5_0,5_1}_impl for a whole row.</summary>
    private static void WeightedLegacy(WeightFormat f, float* x, long n, byte* dst, float* importance)
    {
        float* weight = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        byte* lu = stackalloc byte[32];
        byte* laux = stackalloc byte[32];
        float sumX2 = 0;
        for (long j = 0; j < n; ++j)
        {
            sumX2 += x[j] * x[j];
        }

        float sigma2 = sumX2 / n;
        long nb = n / 32;
        int bytes = BlockBytes(f);
        for (long ib = 0; ib < nb; ++ib)
        {
            float* xb = x + 32 * ib;
            float* qw = importance + 32 * ib;
            byte* y = dst + bytes * ib;
            for (int j = 0; j < 32; ++j)
            {
                weight[j] = qw[j] * MathF.Sqrt(sigma2 + xb[j] * xb[j]);
            }

            switch (f)
            {
                case WeightFormat.Q4_0:
                {
                    float d = MakeQxQuantsW(32, 8, xb, L, weight);
                    *(ushort*)y = Simd.FloatToHalf(d);
                    for (int j = 0; j < 16; ++j)
                    {
                        y[2 + j] = (byte)(L[j] | (L[j + 16] << 4));
                    }

                    break;
                }

                case WeightFormat.Q4_1:
                {
                    float min;
                    float d = MakeQkx3Quants(32, 15, xb, weight, lu, &min, laux, -0.9f, 0.05f, 36, false);
                    *(ushort*)y = Simd.FloatToHalf(d);
                    *(ushort*)(y + 2) = Simd.FloatToHalf(-min);
                    for (int j = 0; j < 16; ++j)
                    {
                        y[4 + j] = (byte)(lu[j] | (lu[j + 16] << 4));
                    }

                    break;
                }

                case WeightFormat.Q5_0:
                {
                    float d = MakeQxQuantsW(32, 16, xb, L, weight);
                    *(ushort*)y = Simd.FloatToHalf(d);
                    uint qh = 0;
                    for (int j = 0; j < 16; ++j)
                    {
                        byte xi0 = (byte)L[j];
                        byte xi1 = (byte)L[j + 16];
                        y[6 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
                        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
                        qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
                    }

                    *(uint*)(y + 2) = qh;
                    break;
                }

                default:
                {
                    float min;
                    float d = MakeQkx3Quants(32, 31, xb, weight, lu, &min, laux, -0.9f, 0.05f, 36, false);
                    *(ushort*)y = Simd.FloatToHalf(d);
                    *(ushort*)(y + 2) = Simd.FloatToHalf(-min);
                    uint qh = 0;
                    for (int j = 0; j < 16; ++j)
                    {
                        byte xi0 = lu[j];
                        byte xi1 = lu[j + 16];
                        y[8 + j] = (byte)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
                        qh |= ((xi0 & 0x10u) >> 4) << (j + 0);
                        qh |= ((xi1 & 0x10u) >> 4) << (j + 16);
                    }

                    *(uint*)(y + 4) = qh;
                    break;
                }
            }
        }
    }
}
