using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's quantize_iq4_nl / quantize_iq4_xs (quantize_row_iq4_nl_impl).
internal static unsafe partial class Quant
{
    private static ReadOnlySpan<sbyte> Iq4Values => [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    /// <summary>One IQ4_NL row; <paramref name="importance"/> may be null (ggml then weights by x²).</summary>
    private static void QuantizeRowIq4Nl(float* x, long n, byte* dst, float* importance)
    {
        long nblock = n / 32;
        for (long ibl = 0; ibl < nblock; ibl++)
        {
            float* qw = importance != null ? importance + 32 * ibl : null;
            byte* blk = dst + ibl * 18;
            QuantizeIq4Impl(32, x + 32 * ibl, (ushort*)blk, blk + 2, null, null, qw, 7);
        }
    }

    /// <summary>One IQ4_XS row; <paramref name="importance"/> may be null (ggml then weights by x²).</summary>
    private static void QuantizeRowIq4Xs(float* x, long n, byte* dst, float* importance)
    {
        long nblock = n / 256;
        for (long ibl = 0; ibl < nblock; ibl++)
        {
            float* qw = importance != null ? importance + 256 * ibl : null;
            byte* blk = dst + ibl * 136;
            QuantizeIq4Impl(256, x + 256 * ibl, (ushort*)blk, blk + 8, (ushort*)(blk + 2), blk + 4, qw, 7);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BestIndexIq4Nl(float* mid, float v)
    {
        int l = 15;
        for (int k = 0; k < 15; k++)
        {
            l -= v < mid[k] ? 1 : 0;
        }

        return l;
    }

    /// <summary>ggml quantize_row_iq4_nl_impl with block_size 32 and the IQ4_NL codebook.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq4Impl(int superBlockSize, float* x, ushort* dh, byte* q4, ushort* scalesH, byte* scalesL, float* quantWeights, int ntry)
    {
        const int blockSize = 32;
        ReadOnlySpan<sbyte> values = Iq4Values;
        float sigma2 = 0;
        for (int j = 0; j < superBlockSize; j++)
        {
            sigma2 += x[j] * x[j];
        }

        sigma2 *= 2f / superBlockSize;

        new Span<byte>(q4, superBlockSize / 2).Clear();
        dh[0] = Simd.FloatToHalf(0f);

        float* mid = stackalloc float[15];
        float* fval = stackalloc float[16];
        for (int k = 0; k < 15; k++)
        {
            mid[k] = 0.5f * (values[k] + values[k + 1]);
        }

        for (int k = 0; k < 16; k++)
        {
            fval[k] = values[k];
        }

        byte* l = stackalloc byte[256];
        float* scales = stackalloc float[8];
        float* weight = stackalloc float[blockSize];
        float* idt = stackalloc float[16];
        float* sqx = stackalloc float[16];
        float* sq2 = stackalloc float[16];
        new Span<byte>(l, 256).Clear();
        float maxScale = 0;
        float amaxScale = 0;
        int nbk = superBlockSize / blockSize;
        for (int ib = 0; ib < nbk; ib++)
        {
            float* xb = x + ib * blockSize;
            byte* lb = l + ib * blockSize;
            if (quantWeights != null)
            {
                float* qw = quantWeights + ib * blockSize;
                for (int j = 0; j < blockSize; j++)
                {
                    weight[j] = qw[j] * MathF.Sqrt(sigma2 + xb[j] * xb[j]);
                }
            }
            else
            {
                for (int j = 0; j < blockSize; j++)
                {
                    weight[j] = xb[j] * xb[j];
                }
            }

            float amax = 0;
            float max = 0;
            for (int j = 0; j < blockSize; j++)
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

            float d = ntry > 0 ? -max / values[0] : max / values[0];
            int nt = ntry >= 0 ? 2 * ntry + 2 : 1;
            idt[0] = 1 / d;
            for (int t = 1; t < nt; t++)
            {
                idt[t] = (t - 1 - ntry + values[0]) / max;
            }

            for (int t = 0; t < nt; t++)
            {
                sqx[t] = 0;
                sq2[t] = 0;
            }

            for (int j = 0; j < blockSize; j++)
            {
                lb[j] = (byte)BestIndexIq4Nl(mid, idt[0] * xb[j]);
            }

            for (int j = 0; j < blockSize; j++)
            {
                float w = weight[j];
                for (int t = 0; t < nt; t++)
                {
                    float q = fval[BestIndexIq4Nl(mid, idt[t] * xb[j])];
                    sqx[t] += w * q * xb[j];
                    sq2[t] += w * q * q;
                }
            }

            d = sq2[0] > 0 ? sqx[0] / sq2[0] : 0f;
            float best = d * sqx[0];
            for (int t = 1; t < nt; t++)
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

        if (nbk > 1)
        {
            new Span<byte>(scalesH, ((nbk + 7) / 8) * sizeof(ushort)).Clear();
            float d = -maxScale / 32;
            dh[0] = Simd.FloatToHalf(d);
            float id = d != 0f ? 1 / d : 0f;
            for (int ib = 0; ib < nbk; ib++)
            {
                int li = NearestInt(id * scales[ib]);
                li = Math.Max(-32, Math.Min(31, li));
                float dl = d * li;
                float idl = dl != 0f ? 1 / dl : 0f;
                byte* lb = l + ib * blockSize;
                float* xb = x + ib * blockSize;
                for (int j = 0; j < blockSize; j++)
                {
                    lb[j] = (byte)BestIndexIq4Nl(mid, idl * xb[j]);
                }

                li += 32;
                byte lL = (byte)(li & 0xf);
                byte lH = (byte)(li >> 4);
                if (ib % 2 == 0)
                {
                    scalesL[ib / 2] = lL;
                }
                else
                {
                    scalesL[ib / 2] |= (byte)(lL << 4);
                }

                scalesH[ib / 8] |= (ushort)(lH << (2 * (ib % 8)));
            }
        }
        else
        {
            dh[0] = Simd.FloatToHalf(scales[0]);
            if (ntry > 0)
            {
                float id = scales[0] != 0f ? 1 / scales[0] : 0;
                for (int j = 0; j < superBlockSize; j++)
                {
                    l[j] = (byte)BestIndexIq4Nl(mid, id * x[j]);
                }
            }
        }

        for (int i = 0; i < superBlockSize / 32; i++)
        {
            for (int j = 0; j < 16; j++)
            {
                q4[16 * i + j] = (byte)(l[32 * i + j] | (l[32 * i + 16 + j] << 4));
            }
        }
    }
}
