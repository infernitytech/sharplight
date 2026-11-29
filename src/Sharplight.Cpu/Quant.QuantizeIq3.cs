using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's IQ3_XXS / IQ3_S quantizers (ggml-quants.c: quantize_row_iq3_xxs_impl with grid size 256 as called by
// quantize_iq3_xxs, quantize_row_iq3_s_impl with block size 32 as called by quantize_iq3_s; #308). The float arithmetic keeps ggml's
// operation order and is never fused. The grid / map / neighbour tables are those of iq3xs_init_impl (Iq3GridSearch).
internal static unsafe partial class Quant
{
    private const float GroupMaxEpsIq3Xxs = 1e-8f;

    /// <summary>
    /// ggml's quantize_iq3_xxs for one row of <paramref name="n"/> values (a multiple of 256): blocks { f16 d; u8 qs[64];
    /// u32 scales_and_signs[8] } of 98 bytes, with <paramref name="qw"/> importance weights or x^2 as weights when it is null.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq3XxsRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockBytes = 98;
        const int quantBytes = 96;
        Iq3GridSearch tables = Iq3GridSearch.Xxs;
        float* scales = stackalloc float[8];
        float* weight = stackalloc float[32];
        float* xval = stackalloc float[32];
        float* waux = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        sbyte* laux = stackalloc sbyte[32];
        bool* onGrid = stackalloc bool[8];
        bool* onGridAux = stackalloc bool[8];
        byte* blockSigns = stackalloc byte[4];
        byte* q3 = stackalloc byte[3 * 32 + 8];
        uint* scalesAndSigns = (uint*)(q3 + 64);
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbours = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                *(ushort*)y = Simd.FloatToHalf(0f);
                new Span<byte>(q3, 3 * 32 + 8).Clear();
                float maxScale = 0;
                float* xbl = x + 256 * ibl;
                float sigma2 = Iq3Sigma2(xbl);
                for (int ib = 0; ib < 8; ++ib)
                {
                    float* xb = xbl + 32 * ib;
                    Iq3Weights(xb, qw != null ? qw + 256 * ibl + 32 * ib : null, sigma2, weight, waux);
                    for (int k = 0; k < 4; ++k)
                    {
                        int nflip = 0;
                        int s = 0;
                        for (int i = 0; i < 8; ++i)
                        {
                            if (xb[8 * k + i] >= 0)
                            {
                                xval[8 * k + i] = xb[8 * k + i];
                            }
                            else
                            {
                                xval[8 * k + i] = -xb[8 * k + i];
                                ++nflip;
                                s |= 1 << i;
                            }
                        }

                        if (nflip % 2 != 0)
                        {
                            int imin = 0;
                            float min = weight[8 * k + imin] * xb[8 * k + imin] * xb[8 * k + imin];
                            for (int i = 1; i < 8; ++i)
                            {
                                float ax = weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                                if (ax < min)
                                {
                                    min = ax;
                                    imin = i;
                                }
                            }

                            xval[8 * k + imin] = -xval[8 * k + imin];
                            s ^= 1 << imin;
                        }

                        blockSigns[k] = (byte)(s & 127);
                    }

                    float max = Iq3Max(xval);
                    new Span<byte>(L, 32).Clear();
                    if (max < GroupMaxEpsIq3Xxs)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    float scale = Iq3SearchScale(grid, map, neighbours, xval, weight, waux, L, laux, onGrid, onGridAux, max, 15, true);
                    if (scale < 0)
                    {
                        scale = -scale;
                        for (int k = 0; k < 4; ++k)
                        {
                            blockSigns[k] = (byte)(~blockSigns[k] & 127);
                        }
                    }

                    for (int k = 0; k < 8; ++k)
                    {
                        q3[8 * ib + k] = (byte)Iq3GridIndex(map, L + 4 * k);
                    }

                    scalesAndSigns[ib] = (uint)(blockSigns[0] | (blockSigns[1] << 7) | (blockSigns[2] << 14) | (blockSigns[3] << 21));
                    scales[ib] = scale;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    new Span<byte>(y + 2, quantBytes).Clear();
                    continue;
                }

                float d = maxScale / 31;
                *(ushort*)y = Simd.FloatToHalf(d * 1.0125f);
                float id = 1 / d;
                for (int ib = 0; ib < 8; ++ib)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1));
                    l = Math.Max(0, Math.Min(15, l));
                    scalesAndSigns[ib] |= (uint)l << 28;
                }

                Buffer.MemoryCopy(q3, y + 2, quantBytes, quantBytes);
            }
        }
    }

    /// <summary>
    /// ggml's quantize_iq3_s for one row of <paramref name="n"/> values (a multiple of 256): blocks { f16 d; u8 qs[64]; u8 qh[8];
    /// u8 signs[32]; u8 scales[4] } of 110 bytes, weights as in <see cref="QuantizeIq3XxsRow"/>. As in ggml, an all-zero 32-block
    /// does not advance the qs / signs write positions, so the following blocks' codes move up by one block.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq3SRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockBytes = 110;
        Iq3GridSearch tables = Iq3GridSearch.S;
        float* scales = stackalloc float[8];
        float* weight = stackalloc float[32];
        float* xval = stackalloc float[32];
        float* waux = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        sbyte* laux = stackalloc sbyte[32];
        bool* onGrid = stackalloc bool[8];
        bool* onGridAux = stackalloc bool[8];
        byte* blockSigns = stackalloc byte[4];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbours = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                new Span<byte>(y, blockBytes).Clear();
                *(ushort*)y = Simd.FloatToHalf(0f);
                byte* qs = y + 2;
                byte* qh = y + 66;
                byte* signs = y + 74;
                float maxScale = 0;
                float* xbl = x + 256 * ibl;
                float sigma2 = Iq3Sigma2(xbl);
                for (int ib = 0; ib < 8; ++ib)
                {
                    float* xb = xbl + 32 * ib;
                    Iq3Weights(xb, qw != null ? qw + 256 * ibl + 32 * ib : null, sigma2, weight, waux);
                    for (int k = 0; k < 4; ++k)
                    {
                        int s = 0;
                        for (int i = 0; i < 8; ++i)
                        {
                            if (xb[8 * k + i] >= 0)
                            {
                                xval[8 * k + i] = xb[8 * k + i];
                            }
                            else
                            {
                                xval[8 * k + i] = -xb[8 * k + i];
                                s |= 1 << i;
                            }
                        }

                        blockSigns[k] = (byte)s;
                    }

                    float max = Iq3Max(xval);
                    new Span<byte>(L, 32).Clear();
                    if (max == 0)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    float scale = Iq3SearchScale(grid, map, neighbours, xval, weight, waux, L, laux, onGrid, onGridAux, max, 9, false);
                    if (scale < 0)
                    {
                        scale = -scale;
                        for (int k = 0; k < 4; ++k)
                        {
                            blockSigns[k] = (byte)~blockSigns[k];
                        }
                    }

                    for (int k = 0; k < 8; ++k)
                    {
                        int gridIndex = Iq3GridIndex(map, L + 4 * k);
                        qs[k] = (byte)(gridIndex & 255);
                        qh[(ib * 8 + k) / 8] |= (byte)((gridIndex >> 8) << ((ib * 8 + k) % 8));
                    }

                    qs += 8;
                    for (int k = 0; k < 4; ++k)
                    {
                        signs[k] = blockSigns[k];
                    }

                    signs += 4;
                    scales[ib] = scale;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    continue;
                }

                float d = maxScale / 31;
                *(ushort*)y = Simd.FloatToHalf(d * 1.033f);
                float id = 1 / d;
                for (int ib = 0; ib < 8; ib += 2)
                {
                    int l1 = NearestInt(0.5f * (id * scales[ib + 0] - 1));
                    l1 = Math.Max(0, Math.Min(15, l1));
                    int l2 = NearestInt(0.5f * (id * scales[ib + 1] - 1));
                    l2 = Math.Max(0, Math.Min(15, l2));
                    y[106 + ib / 2] = (byte)(l1 | (l2 << 4));
                }
            }
        }
    }

    /// <summary>The super-block's sigma2 = 2 * sum(x^2) / 256, summed in order.</summary>
    private static float Iq3Sigma2(float* xbl)
    {
        float sumx2 = 0;
        for (int i = 0; i < 256; ++i)
        {
            sumx2 += xbl[i] * xbl[i];
        }

        return 2 * sumx2 / 256;
    }

    /// <summary>The 32 weights (qw * sqrt(sigma2 + x^2), or x^2 without importance) and their square roots.</summary>
    private static void Iq3Weights(float* xb, float* qw, float sigma2, float* weight, float* waux)
    {
        if (qw != null)
        {
            for (int i = 0; i < 32; ++i)
            {
                weight[i] = qw[i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
            }
        }
        else
        {
            for (int i = 0; i < 32; ++i)
            {
                weight[i] = xb[i] * xb[i];
            }
        }

        for (int i = 0; i < 32; ++i)
        {
            waux[i] = MathF.Sqrt(weight[i]);
        }
    }

    /// <summary>ggml's MAX fold over the 32 absolute values.</summary>
    private static float Iq3Max(float* xval)
    {
        float max = xval[0];
        for (int i = 1; i < 32; ++i)
        {
            max = max > xval[i] ? max : xval[i];
        }

        return max;
    }

    /// <summary>The grid index of four levels, which must be a grid point (ggml aborts otherwise).</summary>
    private static int Iq3GridIndex(int* map, sbyte* L)
    {
        int u = 0;
        for (int i = 0; i < 4; ++i)
        {
            u |= L[i] << (3 * i);
        }

        int gridIndex = map[u];
        if (gridIndex < 0)
        {
            throw new InvalidOperationException($"IQ3 quantization found point {u} not on the grid.");
        }

        return gridIndex;
    }

    /// <summary>
    /// The scale search shared by quantize_row_iq3_xxs_impl and quantize_row_iq3_s_impl for one 32-block: scales
    /// (15 + is * 0.2) / max for is in [-<paramref name="isRange"/>, <paramref name="isRange"/>] with off-grid groups snapped to their
    /// best neighbour, then one refinement pass at the best scale. <paramref name="xxs"/> selects IQ3_XXS's variant (groups start on
    /// the grid and the refinement skips groups that are on it). Writes the levels to <paramref name="L"/>; returns the scale.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Iq3SearchScale(byte* grid, int* map, ushort* neighbours, float* xval, float* weight, float* waux, sbyte* L, sbyte* laux,
        bool* onGrid, bool* onGridAux, float max, int isRange, bool xxs)
    {
        const int kMaxQ = 8;
        float best = 0;
        float scale = max / (2 * kMaxQ - 1);
        for (int k = 0; k < 8; ++k)
        {
            onGrid[k] = xxs;
        }

        for (int @is = -isRange; @is <= isRange; ++@is)
        {
            float id = (2 * kMaxQ - 1 + @is * 0.2f) / max;
            float thisScale = 1 / id;
            for (int k = 0; k < 8; ++k)
            {
                for (int i = 0; i < 4; ++i)
                {
                    int l = NearestInt(0.5f * (id * xval[4 * k + i] - 1));
                    laux[4 * k + i] = (sbyte)Math.Max(0, Math.Min(kMaxQ - 1, l));
                }

                int u = 0;
                for (int i = 0; i < 4; ++i)
                {
                    u |= laux[4 * k + i] << (3 * i);
                }

                onGridAux[k] = true;
                if (map[u] < 0)
                {
                    onGridAux[k] = false;
                    Iq3FindBestNeighbour(neighbours - map[u] - 1, grid, xval + 4 * k, waux + 4 * k, thisScale, laux + 4 * k);
                }
            }

            float sumqx = 0;
            float sumq2 = 0;
            for (int i = 0; i < 32; ++i)
            {
                float w = weight[i];
                float q = 2 * laux[i] + 1;
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }

            if (sumq2 > 0 && sumqx * sumqx > best * sumq2)
            {
                scale = sumqx / sumq2;
                best = scale * sumqx;
                for (int i = 0; i < 32; ++i)
                {
                    L[i] = laux[i];
                }

                for (int k = 0; k < 8; ++k)
                {
                    onGrid[k] = onGridAux[k];
                }
            }
        }

        int notOnGrid = 0;
        for (int k = 0; k < 8; ++k)
        {
            if (!onGrid[k])
            {
                ++notOnGrid;
            }
        }

        if (notOnGrid > 0 && scale > 0)
        {
            float id = 1 / scale;
            for (int k = 0; k < 8; ++k)
            {
                if (xxs && onGrid[k])
                {
                    continue;
                }

                int u = 0;
                for (int i = 0; i < 4; ++i)
                {
                    int l = NearestInt(0.5f * (id * xval[4 * k + i] - 1));
                    l = Math.Max(0, Math.Min(kMaxQ - 1, l));
                    u |= l << (3 * i);
                }

                int gridIndex = map[u];
                if (gridIndex < 0)
                {
                    gridIndex = Iq3FindBestNeighbour(neighbours - map[u] - 1, grid, xval + 4 * k, waux + 4 * k, scale, L + 4 * k);
                }

                byte* pg = grid + 4 * gridIndex;
                for (int i = 0; i < 4; ++i)
                {
                    L[4 * k + i] = (sbyte)((pg[i] - 1) / 2);
                }
            }

            float sumqx = 0;
            float sumq2 = 0;
            for (int i = 0; i < 32; ++i)
            {
                float w = weight[i];
                float q = 2 * L[i] + 1;
                sumqx += w * xval[i] * q;
                sumq2 += w * q * q;
            }

            if (sumq2 > 0)
            {
                scale = sumqx / sumq2;
            }
        }

        return scale;
    }

    /// <summary>ggml's iq3_find_best_neighbour: the listed grid point nearest to xval / scale (first on ties); writes its levels to L.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Iq3FindBestNeighbour(ushort* neighbours, byte* grid, float* xval, float* weight, float scale, sbyte* L)
    {
        int count = neighbours[0];
        float bestD2 = float.MaxValue;
        int gridIndex = -1;
        for (int j = 1; j <= count; ++j)
        {
            byte* pg = grid + 4 * neighbours[j];
            float d2 = 0;
            for (int i = 0; i < 4; ++i)
            {
                float q = pg[i];
                float diff = scale * q - xval[i];
                d2 += weight[i] * diff * diff;
            }

            if (d2 < bestD2)
            {
                bestD2 = d2;
                gridIndex = neighbours[j];
            }
        }

        if (gridIndex < 0)
        {
            throw new InvalidOperationException("IQ3 quantization found no grid neighbour (non-finite input).");
        }

        byte* best = grid + 4 * gridIndex;
        for (int i = 0; i < 4; ++i)
        {
            L[i] = (sbyte)((best[i] - 1) / 2);
        }

        return gridIndex;
    }
}
