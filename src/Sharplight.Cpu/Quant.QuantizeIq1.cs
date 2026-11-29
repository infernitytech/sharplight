using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's IQ1_S / IQ1_M quantizers (ggml-quants.c: quantize_row_iq1_{s,m}_impl with iq1_find_best_neighbour2, #308).
// The float arithmetic keeps ggml's operation order and is never fused.
internal static unsafe partial class Quant
{
    private const float GroupMaxEpsIq1S = 1e-12f;
    private const float GroupMaxEpsIq1M = 1e-7f;

    /// <summary>
    /// The order in which ggml's qsort with iq1_sort_helper leaves the (value, index) pairs of a block: ascending values, equal values
    /// in index order. glibc's qsort is a stable merge sort for arrays this small, and so is this insertion sort.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Iq1SortedOrder(float* xb, int n, int* idx)
    {
        for (int j = 0; j < n; ++j)
        {
            int i = j;
            float v = xb[j];
            while (i > 0 && xb[idx[i - 1]] > v)
            {
                idx[i] = idx[i - 1];
                --i;
            }

            idx[i] = j;
        }
    }

    /// <summary>
    /// ggml's iq1_find_best_neighbour2: among the neighbour list the grid point whose values xx[level] at <paramref name="scale"/> have
    /// the smallest weighted squared error; writes its levels to <paramref name="L"/> and returns its index. ggml's fallback over the
    /// whole grid (no neighbour scores below FLT_MAX: only for non-finite input) indexes xval with the grid index, out of bounds; it is
    /// ported with the intended per-value index.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Iq1FindBestNeighbour2(ushort* neighbours, byte* grid, int gridSize, float* xval, float* weight, float scale, float* xx,
        sbyte* L)
    {
        int numNeighbours = neighbours[0];
        float bestScore = float.MaxValue;
        int gridIndex = -1;
        for (int j = 1; j <= numNeighbours; ++j)
        {
            float d2 = Iq1Distance(grid + 8 * neighbours[j], xval, weight, scale, xx);
            if (d2 < bestScore)
            {
                bestScore = d2;
                gridIndex = neighbours[j];
            }
        }

        if (gridIndex < 0)
        {
            for (int i = 0; i < gridSize; ++i)
            {
                float d2 = Iq1Distance(grid + 8 * i, xval, weight, scale, xx);
                if (d2 < bestScore)
                {
                    bestScore = d2;
                    gridIndex = i;
                }
            }
        }

        if (gridIndex < 0)
        {
            throw new InvalidOperationException("iq1 neighbour search found no grid point (non-finite input).");
        }

        byte* best = grid + 8 * gridIndex;
        for (int i = 0; i < 8; ++i)
        {
            L[i] = (sbyte)((best[i] - 1) / 2);
        }

        return gridIndex;
    }

    /// <summary>The weighted squared error of one grid point's values xx[level] at a scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Iq1Distance(byte* pg, float* xval, float* weight, float scale, float* xx)
    {
        float d2 = 0;
        for (int i = 0; i < 8; ++i)
        {
            float q = xx[(pg[i] - 1) / 2];
            float w = weight[i];
            float diff = scale * q - xval[i];
            d2 += w * diff * diff;
        }

        return d2;
    }

    /// <summary>
    /// The grid index of each group of eight levels of a block; off-grid groups take their best neighbour (L updated). Returns
    /// whether all groups were on the grid.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool Iq1GridIndices(int groups, sbyte* L, float* xb, float* weight, float scale, float* xx0, float* xx1, byte* grid,
        int gridSize, int* map, ushort* neighbourLists, ushort* index)
    {
        bool allOnGrid = true;
        for (int k = 0; k < groups; ++k)
        {
            float* xx = k == 0 ? xx0 : xx1;
            int u = Iq2PackLevels(L + 8 * k);
            int gridIndex = map[u];
            if (gridIndex < 0)
            {
                allOnGrid = false;
                gridIndex = Iq1FindBestNeighbour2(neighbourLists - map[u] - 1, grid, gridSize, xb + 8 * k, weight + 8 * k, scale, xx, L + 8 * k);
            }

            index[k] = (ushort)gridIndex;
        }

        return allOnGrid;
    }

    /// <summary>The least-squares scale of a block's grid points (values xx[level]); keeps <paramref name="scale"/> unless both sums are positive.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Iq1RefitScale(int groups, ushort* index, byte* grid, float* xb, float* weight, float* xx0, float* xx1, float scale)
    {
        float sumqx = 0;
        float sumq2 = 0;
        for (int k = 0; k < groups; ++k)
        {
            float* xx = k == 0 ? xx0 : xx1;
            byte* pg = grid + 8 * index[k];
            for (int j = 0; j < 8; ++j)
            {
                float w = weight[8 * k + j];
                float q = xx[(pg[j] - 1) / 2];
                sumqx += w * q * xb[8 * k + j];
                sumq2 += w * q * q;
            }
        }

        return sumqx > 0 && sumq2 > 0 ? sumqx / sumq2 : scale;
    }

    /// <summary>Levels 0 / 1 / 2 for the sorted positions below <paramref name="i1"/>, below <paramref name="i2"/> and from it on.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Iq1SplitLevels(int n, int* idx, int i1, int i2, sbyte* L)
    {
        for (int j = 0; j < i1; ++j)
        {
            L[idx[j]] = 0;
        }

        for (int j = i1; j < i2; ++j)
        {
            L[idx[j]] = 1;
        }

        for (int j = i2; j < n; ++j)
        {
            L[idx[j]] = 2;
        }
    }

    /// <summary>ggml's quantize_iq1_s for one row of <paramref name="n"/> values (a multiple of 256); <paramref name="qw"/> is required.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq1SRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockSize = 32;
        const int blockBytes = 50;
        var tables = Iq2GridSearch.Iq1;
        int gridSize = tables.Grid.Length / 8;
        float* xp = stackalloc float[3] { -1 + Iq1Delta, Iq1Delta, 1 + Iq1Delta };
        float* xm = stackalloc float[3] { -1 - Iq1Delta, -Iq1Delta, 1 - Iq1Delta };
        float* scales = stackalloc float[8];
        float* weight = stackalloc float[blockSize];
        float* sumx = stackalloc float[blockSize + 1];
        float* sumw = stackalloc float[blockSize + 1];
        int* idx = stackalloc int[blockSize];
        sbyte* L = stackalloc sbyte[blockSize];
        ushort* index = stackalloc ushort[4];
        sbyte* shifts = stackalloc sbyte[8];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbourLists = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                byte* qs = y + 2;
                ushort* qh = (ushort*)(y + 34);
                *(ushort*)y = Simd.FloatToHalf(0f);
                new Span<byte>(qs, 48).Clear();
                float maxScale = 0;
                float* xbl = x + 256 * ibl;
                float sigma2 = 2 * SumX2Of256(xbl) / 256;
                for (int ib = 0; ib < 256 / blockSize; ++ib)
                {
                    float* xb = xbl + blockSize * ib;
                    float* qwb = qw + 256 * ibl + blockSize * ib;
                    for (int i = 0; i < blockSize; ++i)
                    {
                        weight[i] = qwb[i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
                    }

                    float max = MathF.Abs(xb[0]);
                    for (int i = 1; i < blockSize; ++i)
                    {
                        float ax = MathF.Abs(xb[i]);
                        max = max > ax ? max : ax;
                    }

                    if (max < GroupMaxEpsIq1S)
                    {
                        scales[ib] = 0;
                        shifts[ib] = 1;
                        continue;
                    }

                    Iq1SortedOrder(xb, blockSize, idx);
                    sumx[0] = 0;
                    sumw[0] = 0;
                    for (int j = 0; j < blockSize; ++j)
                    {
                        int i = idx[j];
                        sumx[j + 1] = sumx[j] + weight[i] * xb[i];
                        sumw[j + 1] = sumw[j] + weight[i];
                    }

                    float bestScore = -float.MaxValue;
                    float scale = max;
                    int besti1 = -1;
                    int besti2 = -1;
                    int bestShift = 0;
                    for (int i1 = 0; i1 <= blockSize; ++i1)
                    {
                        for (int i2 = i1; i2 <= blockSize; ++i2)
                        {
                            float sumqx = (sumx[i1] - sumx[0]) * xp[0] + (sumx[i2] - sumx[i1]) * xp[1] + (sumx[blockSize] - sumx[i2]) * xp[2];
                            float sumq2 = (sumw[i1] - sumw[0]) * xp[0] * xp[0] + (sumw[i2] - sumw[i1]) * xp[1] * xp[1] +
                                (sumw[blockSize] - sumw[i2]) * xp[2] * xp[2];
                            if (sumq2 > 0 && sumqx * sumqx > bestScore * sumq2)
                            {
                                scale = sumqx / sumq2;
                                bestScore = scale * sumqx;
                                besti1 = i1;
                                besti2 = i2;
                                bestShift = 1;
                            }

                            sumqx = (sumx[i1] - sumx[0]) * xm[0] + (sumx[i2] - sumx[i1]) * xm[1] + (sumx[blockSize] - sumx[i2]) * xm[2];
                            sumq2 = (sumw[i1] - sumw[0]) * xm[0] * xm[0] + (sumw[i2] - sumw[i1]) * xm[1] * xm[1] +
                                (sumw[blockSize] - sumw[i2]) * xm[2] * xm[2];
                            if (sumq2 > 0 && sumqx * sumqx > bestScore * sumq2)
                            {
                                scale = sumqx / sumq2;
                                bestScore = scale * sumqx;
                                besti1 = i1;
                                besti2 = i2;
                                bestShift = -1;
                            }
                        }
                    }

                    if (besti1 < 0 || besti2 < 0 || bestShift == 0)
                    {
                        scales[ib] = 0;
                        shifts[ib] = 1;
                        continue;
                    }

                    Iq1SplitLevels(blockSize, idx, besti1, besti2, L);
                    if (scale < 0)
                    {
                        for (int j = 0; j < blockSize; ++j)
                        {
                            L[j] = (sbyte)(2 - L[j]);
                        }

                        scale = -scale;
                        bestShift = -bestShift;
                    }

                    float* xx = bestShift == 1 ? xp : xm;
                    bool allOnGrid = Iq1GridIndices(blockSize / 8, L, xb, weight, scale, xx, xx, grid, gridSize, map, neighbourLists, index);
                    if (!allOnGrid)
                    {
                        scale = Iq1RefitScale(blockSize / 8, index, grid, xb, weight, xx, xx, scale);
                    }

                    int h = 0;
                    for (int k = 0; k < blockSize / 8; ++k)
                    {
                        qs[(blockSize / 8) * ib + k] = (byte)(index[k] & 255);
                        h |= (index[k] >> 8) << (3 * k);
                    }

                    qh[ib] = (ushort)h;
                    scales[ib] = scale;
                    shifts[ib] = (sbyte)bestShift;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    continue;
                }

                float d = maxScale / 15;
                *(ushort*)y = Simd.FloatToHalf(d * 1.125f);
                float id = 1 / d;
                for (int ib = 0; ib < 256 / blockSize; ++ib)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1));
                    l = Math.Max(0, Math.Min(7, l));
                    if (shifts[ib] == -1)
                    {
                        l |= 8;
                    }

                    qh[ib] |= (ushort)(l << 12);
                }
            }
        }
    }

    /// <summary>ggml's quantize_iq1_m for one row of <paramref name="n"/> values (a multiple of 256); <paramref name="qw"/> may be null.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq1MRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockSize = 16;
        const int blockBytes = 56;
        var tables = Iq2GridSearch.Iq1;
        int gridSize = tables.Grid.Length / 8;
        float* xp = stackalloc float[3] { -1 + Iq1Delta, Iq1Delta, 1 + Iq1Delta };
        float* xm = stackalloc float[3] { -1 - Iq1Delta, -Iq1Delta, 1 - Iq1Delta };
        byte* masks = stackalloc byte[4] { 0x00, 0x80, 0x08, 0x88 };
        float* scales = stackalloc float[16];
        float* weight = stackalloc float[blockSize];
        int* idx = stackalloc int[blockSize];
        sbyte* L = stackalloc sbyte[blockSize];
        ushort* index = stackalloc ushort[2];
        sbyte* shifts = stackalloc sbyte[16];
        float* px = stackalloc float[2 * (blockSize + 1)];
        float* pw = stackalloc float[2 * (blockSize + 1)];
        float* sumqx = stackalloc float[4];
        float* sumq2 = stackalloc float[4];
        float p2 = xp[2];
        float m2 = xm[2];
        float cp1 = xp[0] * xp[0] - xp[1] * xp[1];
        float cp2 = xp[1] * xp[1] - xp[2] * xp[2];
        float cm1 = xm[0] * xm[0] - xm[1] * xm[1];
        float cm2 = xm[1] * xm[1] - xm[2] * xm[2];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbourLists = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                byte* qs = y;
                byte* qh = y + 32;
                ushort* sc = (ushort*)(y + 48);
                new Span<byte>(y, blockBytes).Clear();
                float maxScale = 0;
                float* xbl = x + 256 * ibl;
                float sigma2 = 2 * SumX2Of256(xbl) / 256;
                for (int ib = 0; ib < 256 / blockSize; ++ib)
                {
                    float* xb = xbl + blockSize * ib;
                    Iq1MWeights(xb, qw != null ? qw + 256 * ibl + blockSize * ib : null, sigma2, weight);
                    float max = MathF.Abs(xb[0]);
                    for (int i = 1; i < blockSize; ++i)
                    {
                        float ax = MathF.Abs(xb[i]);
                        max = max > ax ? max : ax;
                    }

                    if (max < GroupMaxEpsIq1M)
                    {
                        scales[ib] = 0;
                        shifts[ib] = 0;
                        continue;
                    }

                    Iq1SortedOrder(xb, blockSize, idx);
                    float bestScore = -float.MaxValue;
                    float scale = max;
                    int besti1 = -1;
                    int besti2 = -1;
                    int bestK = -1;
                    // Prefix sums per half of the block (px[h * 17 + j]), because each half can use a different shift.
                    float* px0 = px;
                    float* px1 = px + blockSize + 1;
                    float* pw0 = pw;
                    float* pw1 = pw + blockSize + 1;
                    px0[0] = 0;
                    px1[0] = 0;
                    pw0[0] = 0;
                    pw1[0] = 0;
                    for (int j = 0; j < blockSize; ++j)
                    {
                        int i = idx[j];
                        int h = i < blockSize / 2 ? 0 : 1;
                        float* pxh = h == 0 ? px0 : px1;
                        float* pxo = h == 0 ? px1 : px0;
                        float* pwh = h == 0 ? pw0 : pw1;
                        float* pwo = h == 0 ? pw1 : pw0;
                        pxh[j + 1] = pxh[j] + weight[i] * xb[i];
                        pxo[j + 1] = pxo[j];
                        pwh[j + 1] = pwh[j] + weight[i];
                        pwo[j + 1] = pwo[j];
                    }

                    float txs0 = px0[blockSize];
                    float txs1 = px1[blockSize];
                    float tws0 = pw0[blockSize];
                    float tws1 = pw1[blockSize];
                    for (int i1 = 0; i1 <= blockSize; ++i1)
                    {
                        for (int i2 = i1; i2 <= blockSize; ++i2)
                        {
                            float sx0 = px0[i1] + px0[i2];
                            float qxp0 = txs0 * p2 - sx0;
                            float qxm0 = txs0 * m2 - sx0;
                            float q2p0 = tws0 * p2 * p2 + pw0[i1] * cp1 + pw0[i2] * cp2;
                            float q2m0 = tws0 * m2 * m2 + pw0[i1] * cm1 + pw0[i2] * cm2;
                            float sx1 = px1[i1] + px1[i2];
                            float qxp1 = txs1 * p2 - sx1;
                            float qxm1 = txs1 * m2 - sx1;
                            float q2p1 = tws1 * p2 * p2 + pw1[i1] * cp1 + pw1[i2] * cp2;
                            float q2m1 = tws1 * m2 * m2 + pw1[i1] * cm1 + pw1[i2] * cm2;
                            sumqx[0] = qxp0 + qxp1;
                            sumqx[1] = qxp0 + qxm1;
                            sumqx[2] = qxm0 + qxp1;
                            sumqx[3] = qxm0 + qxm1;
                            sumq2[0] = q2p0 + q2p1;
                            sumq2[1] = q2p0 + q2m1;
                            sumq2[2] = q2m0 + q2p1;
                            sumq2[3] = q2m0 + q2m1;
                            for (int k = 0; k < 4; ++k)
                            {
                                if (sumq2[k] > 0 && sumqx[k] * sumqx[k] > bestScore * sumq2[k])
                                {
                                    scale = sumqx[k] / sumq2[k];
                                    bestScore = scale * sumqx[k];
                                    besti1 = i1;
                                    besti2 = i2;
                                    bestK = k;
                                }
                            }
                        }
                    }

                    if (besti1 < 0 || besti2 < 0 || bestK < 0)
                    {
                        scales[ib] = 0;
                        shifts[ib] = 0;
                        continue;
                    }

                    Iq1SplitLevels(blockSize, idx, besti1, besti2, L);
                    if (scale < 0)
                    {
                        for (int j = 0; j < blockSize; ++j)
                        {
                            L[j] = (sbyte)(2 - L[j]);
                        }

                        scale = -scale;
                        bestK = 3 - bestK;
                    }

                    float* xx0 = bestK < 2 ? xp : xm;
                    float* xx1 = bestK % 2 == 0 ? xp : xm;
                    bool allOnGrid = Iq1GridIndices(2, L, xb, weight, scale, xx0, xx1, grid, gridSize, map, neighbourLists, index);
                    if (!allOnGrid)
                    {
                        scale = Iq1RefitScale(2, index, grid, xb, weight, xx0, xx1, scale);
                    }

                    qs[2 * ib + 0] = (byte)(index[0] & 255);
                    qs[2 * ib + 1] = (byte)(index[1] & 255);
                    qh[ib] = (byte)((index[0] >> 8) | ((index[1] >> 8) << 4));
                    scales[ib] = scale;
                    shifts[ib] = (sbyte)bestK;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    continue;
                }

                float d = maxScale / 15;
                float id = 1 / d;
                float sumqxF = 0;
                float sumq2F = 0;
                for (int ib = 0; ib < 256 / blockSize; ++ib)
                {
                    int l = NearestInt(0.5f * (id * scales[ib] - 1));
                    l = Math.Max(0, Math.Min(7, l));
                    sc[ib / 4] |= (ushort)(l << (3 * (ib % 4)));
                    qh[ib] |= masks[shifts[ib]];
                    float* xb = xbl + blockSize * ib;
                    Iq1MWeights(xb, qw != null ? qw + 256 * ibl + blockSize * ib : null, sigma2, weight);
                    for (int k = 0; k < 2; ++k)
                    {
                        float* xx = k == 0 ? (shifts[ib] < 2 ? xp : xm) : (shifts[ib] % 2 == 0 ? xp : xm);
                        byte* pg = grid + 8 * (qs[2 * ib + k] + ((qh[ib] << (8 - 4 * k)) & 0x700));
                        for (int j = 0; j < 8; ++j)
                        {
                            float w = weight[8 * k + j];
                            float q = xx[(pg[j] - 1) / 2] * (2 * l + 1);
                            sumqxF += w * q * xb[8 * k + j];
                            sumq2F += w * q * q;
                        }
                    }
                }

                if (sumq2F > 0)
                {
                    d = sumqxF / sumq2F;
                }

                ushort s = Simd.FloatToHalf(d * 1.1125f);
                sc[0] |= (ushort)((s & 0x000f) << 12);
                sc[1] |= (ushort)((s & 0x00f0) << 8);
                sc[2] |= (ushort)((s & 0x0f00) << 4);
                sc[3] |= (ushort)(s & 0xf000);
            }
        }
    }

    /// <summary>IQ1_M's 16 weights: qw * sqrt(sigma2 + x^2), or x^2 without importance.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Iq1MWeights(float* xb, float* qwb, float sigma2, float* weight)
    {
        if (qwb != null)
        {
            for (int i = 0; i < 16; ++i)
            {
                weight[i] = qwb[i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
            }
        }
        else
        {
            for (int i = 0; i < 16; ++i)
            {
                weight[i] = xb[i] * xb[i];
            }
        }
    }
}
