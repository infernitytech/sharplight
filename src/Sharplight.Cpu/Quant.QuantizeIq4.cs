using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's non-linear 4-bit quantizers (ggml-quants.c: quantize_row_iq4_nl_impl as called by
// quantize_row_iq4_nl_ref, quantize_iq4_nl and quantize_iq4_xs). The float arithmetic keeps ggml's operation order and is never fused.
internal static unsafe partial class Quant
{
    /// <summary>The midpoints (kvalues[k] + kvalues[k + 1]) / 2 of the IQ4_NL codebook <see cref="s_kvalues"/>.</summary>
    private static ReadOnlySpan<float> Iq4NlMidpoints =>
        [-115.5f, -93.5f, -74f, -57f, -42f, -28.5f, -16f, -4.5f, 7f, 19f, 31.5f, 45.5f, 61f, 79f, 101f];

    /// <summary>ggml's best_index_iq4nl: the index of the codebook value nearest to x (counting the midpoints above x).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int BestIndexIq4Nl(float x)
    {
        ReadOnlySpan<float> mid = Iq4NlMidpoints;
        int l = 15;
        for (int k = 0; k < 15; ++k)
        {
            l -= x < mid[k] ? 1 : 0;
        }

        return l;
    }

    /// <summary>
    /// IQ4_NL block { f16 d; u8 qs[16] }. ntry -1 is quantize_row_iq4_nl_ref (one scale guess, no search); ntry 7 is quantize_iq4_nl,
    /// with <paramref name="qw"/> (32 importance weights) or x^2 as weights when it is null. <paramref name="L"/> (32 bytes) carries the
    /// codes across the blocks of one call: for an all-zero block the reference path stores the previous block's codes, as ggml does.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq4Nl(float* x, byte* dst, float* qw, int ntry, byte* L)
    {
        float scale;
        QuantizeIq4Impl(32, x, (ushort*)dst, dst + 2, null, null, &scale, L, qw, ntry);
    }

    /// <summary>IQ4_XS block { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] }: quantize_iq4_xs (ntry 7), weights as in <see cref="QuantizeIq4Nl"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq4Xs(float* x, byte* dst, float* qw)
    {
        byte* L = stackalloc byte[256];
        float* scales = stackalloc float[8];
        QuantizeIq4Impl(256, x, (ushort*)dst, dst + 8, (ushort*)(dst + 2), dst + 4, scales, L, qw, 7);
    }

    /// <summary>ggml's quantize_row_iq4_nl_impl with block_size 32 over one super-block of <paramref name="superBlockSize"/> values.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq4Impl(int superBlockSize, float* x, ushort* dh, byte* q4, ushort* scalesH, byte* scalesL, float* scales, byte* L,
        float* qw, int ntry)
    {
        const int blockSize = 32;
        float sigma2 = 0;
        for (int j = 0; j < superBlockSize; ++j)
        {
            sigma2 += x[j] * x[j];
        }

        sigma2 *= 2f / superBlockSize;
        float* weight = stackalloc float[blockSize];
        float* idt = stackalloc float[16];
        float* sqx = stackalloc float[16];
        float* sq2 = stackalloc float[16];
        float value0 = s_kvalues[0];
        int nb = superBlockSize / blockSize;
        float maxScale = 0;
        float amaxScale = 0;
        for (int ib = 0; ib < nb; ++ib)
        {
            float* xb = x + ib * blockSize;
            byte* lb = L + ib * blockSize;
            for (int j = 0; j < blockSize; ++j)
            {
                weight[j] = qw != null ? qw[ib * blockSize + j] * MathF.Sqrt(sigma2 + xb[j] * xb[j]) : xb[j] * xb[j];
            }

            float amax = 0;
            float max = 0;
            for (int j = 0; j < blockSize; ++j)
            {
                float ax = MathF.Abs(xb[j]);
                if (ax > amax)
                {
                    amax = ax;
                    max = xb[j];
                }
            }

            if (amax < GroupMaxEps)
            {
                scales[ib] = 0;
                continue;
            }

            float d = ntry > 0 ? -max / value0 : max / value0;
            // Lane 0 is the initial guess, lanes 1..nt-1 are itry = -ntry..ntry; each lane sums over j in order.
            int nt = ntry >= 0 ? 2 * ntry + 2 : 1;
            idt[0] = 1 / d;
            for (int t = 1; t < nt; ++t)
            {
                idt[t] = (t - 1 - ntry + s_kvalues[0]) / max;
            }

            for (int t = 0; t < nt; ++t)
            {
                sqx[t] = 0;
                sq2[t] = 0;
            }

            for (int j = 0; j < blockSize; ++j)
            {
                lb[j] = (byte)BestIndexIq4Nl(idt[0] * xb[j]);
            }

            for (int j = 0; j < blockSize; ++j)
            {
                float w = weight[j];
                for (int t = 0; t < nt; ++t)
                {
                    float q = s_kvalues[BestIndexIq4Nl(idt[t] * xb[j])];
                    sqx[t] += w * q * xb[j];
                    sq2[t] += w * q * q;
                }
            }

            d = sq2[0] > 0 ? sqx[0] / sq2[0] : 0f;
            float best = d * sqx[0];
            for (int t = 1; t < nt; ++t)
            {
                if (sq2[t] > 0 && sqx[t] * sqx[t] > best * sq2[t])
                {
                    d = sqx[t] / sq2[t];
                    best = d * sqx[t];
                }
            }

            scales[ib] = d;
            float absD = MathF.Abs(d);
            if (absD > amaxScale)
            {
                amaxScale = absD;
                maxScale = d;
            }
        }

        if (nb > 1)
        {
            *scalesH = 0;
            float d = -maxScale / 32;
            *dh = Simd.FloatToHalf(d);
            float id = d != 0f ? 1 / d : 0f;
            for (int ib = 0; ib < nb; ++ib)
            {
                int l = NearestInt(id * scales[ib]);
                l = Math.Max(-32, Math.Min(31, l));
                float dl = d * l;
                float idl = dl != 0f ? 1 / dl : 0f;
                byte* lb = L + ib * blockSize;
                float* xb = x + ib * blockSize;
                for (int j = 0; j < blockSize; ++j)
                {
                    lb[j] = (byte)BestIndexIq4Nl(idl * xb[j]);
                }

                l += 32;
                byte low = (byte)(l & 0xf);
                byte high = (byte)(l >> 4);
                if (ib % 2 == 0)
                {
                    scalesL[ib / 2] = low;
                }
                else
                {
                    scalesL[ib / 2] |= (byte)(low << 4);
                }

                scalesH[ib / 8] |= (ushort)(high << (2 * (ib % 8)));
            }
        }
        else
        {
            *dh = Simd.FloatToHalf(scales[0]);
            if (ntry > 0)
            {
                float id = scales[0] != 0f ? 1 / scales[0] : 0;
                for (int j = 0; j < superBlockSize; ++j)
                {
                    L[j] = (byte)BestIndexIq4Nl(id * x[j]);
                }
            }
        }

        for (int i = 0; i < superBlockSize / 32; ++i)
        {
            for (int j = 0; j < 16; ++j)
            {
                q4[16 * i + j] = (byte)(L[32 * i + j] | (L[32 * i + 16 + j] << 4));
            }
        }
    }
}
