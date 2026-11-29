using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's 2-bit and 3-bit k-quant reference quantizers (ggml-quants.c: quantize_row_q2_K_ref, quantize_row_q3_K_ref)
// and the block tails they share with the importance-weighted variants (Quant.QuantizeImportance.cs). The float arithmetic keeps
// ggml's operation order and is never fused.
internal static unsafe partial class Quant
{
    /// <summary>Q2_K block: { u8 scales[16]; u8 qs[64]; f16 d; f16 dmin } (scale in the low nibble, minimum in the high nibble).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ2_K(float* x, byte* dst)
    {
        const float q4scale = 15f;
        byte* L = stackalloc byte[256];
        byte* laux = stackalloc byte[16];
        float* weights = stackalloc float[16];
        float* mins = stackalloc float[16];
        float* scales = stackalloc float[16];
        float maxScale = 0;
        float maxMin = 0;
        for (int j = 0; j < 16; ++j)
        {
            for (int l = 0; l < 16; ++l)
            {
                weights[l] = MathF.Abs(x[16 * j + l]);
            }

            scales[j] = MakeQkx2Quants(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], laux, -0.5f, 0.1f, 15, true);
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
                sc[j] = (byte)NearestInt(iscale * scales[j]);
            }

            *(ushort*)(dst + 80) = Simd.FloatToHalf(maxScale / q4scale);
        }
        else
        {
            new Span<byte>(sc, 16).Clear();
            *(ushort*)(dst + 80) = Simd.FloatToHalf(0f);
        }

        if (maxMin > 0)
        {
            float iscale = q4scale / maxMin;
            for (int j = 0; j < 16; ++j)
            {
                sc[j] |= (byte)(NearestInt(iscale * mins[j]) << 4);
            }

            *(ushort*)(dst + 82) = Simd.FloatToHalf(maxMin / q4scale);
        }
        else
        {
            *(ushort*)(dst + 82) = Simd.FloatToHalf(0f);
        }

        RequantizeQ2KCodes(x, dst, L, HalfBitsToFloat(*(ushort*)(dst + 80)), HalfBitsToFloat(*(ushort*)(dst + 82)));
        PackQ2KCodes(dst + 16, L);
    }

    /// <summary>The q2_K tail: recomputes the codes (0..3) of every sub-block with a non-zero scale from the stored d and dmin.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RequantizeQ2KCodes(float* x, byte* dst, byte* L, float dAll, float mAll)
    {
        for (int j = 0; j < 16; ++j)
        {
            float d = dAll * (dst[j] & 0xF);
            if (d == 0f)
            {
                continue;
            }

            float dm = mAll * (dst[j] >> 4);
            for (int ii = 0; ii < 16; ++ii)
            {
                int l = NearestInt((x[16 * j + ii] + dm) / d);
                L[16 * j + ii] = (byte)Math.Max(0, Math.Min(3, l));
            }
        }
    }

    /// <summary>Packs 256 two-bit codes into 64 bytes the way q2_K and q3_K store them (four 32-value groups per 128 values).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackQ2KCodes(byte* qs, byte* L)
    {
        for (int j = 0; j < 256; j += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                qs[j / 4 + l] = (byte)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }
    }

    /// <summary>ggml's make_q3_quants with do_rmse: the scale of n values, with codes biased by nmax in L.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MakeQ3Quants(int n, int nmax, float* x, sbyte* L)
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
            L[i] = (sbyte)l;
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }

        for (int itry = 0; itry < 5; ++itry)
        {
            int changed = 0;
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

        for (int i = 0; i < n; ++i)
        {
            L[i] += (sbyte)nmax;
        }

        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }

    /// <summary>Q3_K block: { u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d }.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeQ3_K(float* x, byte* dst)
    {
        sbyte* L = stackalloc sbyte[256];
        float* scales = stackalloc float[16];
        float maxScale = 0;
        float amax = 0;
        for (int j = 0; j < 16; ++j)
        {
            scales[j] = MakeQ3Quants(16, 4, x + 16 * j, L + 16 * j);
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
                SetScaleQ3K(j, sc, Math.Max(-32, Math.Min(31, (int)l)) + 32);
            }

            *(ushort*)(dst + 108) = Simd.FloatToHalf(1 / iscale);
        }
        else
        {
            *(ushort*)(dst + 108) = Simd.FloatToHalf(0f);
        }

        FinishQ3_K(x, dst, L);
    }

    /// <summary>Packs sub-block j's 6-bit scale (0..63) into the 12 q3_K scale bytes (cleared beforehand).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SetScaleQ3K(int j, byte* sc, int l)
    {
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

    /// <summary>
    /// The q3_K tail: recomputes the codes of every sub-block with a non-zero scale from the stored d and scales, then writes the high
    /// bits into hmask and the low two bits into qs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void FinishQ3_K(float* x, byte* dst, sbyte* L)
    {
        byte* sc = dst + 96;
        float dAll = HalfBitsToFloat(*(ushort*)(dst + 108));
        for (int j = 0; j < 16; ++j)
        {
            int low = j < 8 ? sc[j] & 0xF : sc[j - 8] >> 4;
            sbyte s = (sbyte)((low | (((sc[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32);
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

        byte* hmask = dst;
        new Span<byte>(hmask, 32).Clear();
        int m = 0;
        byte hm = 1;
        for (int j = 0; j < 256; ++j)
        {
            if (L[j] > 3)
            {
                hmask[m] |= hm;
                L[j] -= 4;
            }

            if (++m == 32)
            {
                m = 0;
                hm <<= 1;
            }
        }

        PackQ2KCodes(dst + 32, (byte*)L);
    }
}
