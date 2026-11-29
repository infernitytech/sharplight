using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Bit-exact ports of ggml's IQ2_XXS / IQ2_XS / IQ2_S quantizers (ggml-quants.c: quantize_row_iq2_{xxs,xs,s}_impl with
// iq2_find_best_neighbour, #308). ggml's iq2_find_best_neighbour_cached returns the exact search's result by construction, so only the
// exact search is ported. The float arithmetic keeps ggml's operation order and is never fused.
internal static unsafe partial class Quant
{
    private const float GroupMaxEpsIq2S = 1e-8f;

    /// <summary>
    /// ggml's iq2_find_best_neighbour: among the neighbour list (count first) the grid point with the smallest weighted squared error to
    /// <paramref name="xval"/> at <paramref name="scale"/>; writes its levels 0..2 to <paramref name="L"/> and returns its index.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Iq2FindBestNeighbour(ushort* neighbours, byte* grid, float* xval, float* weight, float scale, sbyte* L)
    {
        int numNeighbours = neighbours[0];
        float bestD2 = float.MaxValue;
        int gridIndex = -1;
        for (int j = 1; j <= numNeighbours; ++j)
        {
            byte* pg = grid + 8 * neighbours[j];
            float d2 = 0;
            for (int i = 0; i < 8; ++i)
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
            throw new InvalidOperationException("iq2 neighbour search found no grid point (non-finite input).");
        }

        byte* best = grid + 8 * gridIndex;
        for (int i = 0; i < 8; ++i)
        {
            L[i] = (sbyte)((best[i] - 1) / 2);
        }

        return gridIndex;
    }

    /// <summary>
    /// The levels of eight values at inverse scale <paramref name="id"/> (ggml's nearest_int(0.5 (id x - 1)) clamped to 0..2) into
    /// <paramref name="L"/>; returns the packed 2-bit index.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Iq2Levels(float* xval, float id, sbyte* L)
    {
        int u = 0;
        for (int i = 0; i < 8; ++i)
        {
            int l = NearestInt(0.5f * (id * xval[i] - 1));
            l = Math.Max(0, Math.Min(2, l));
            L[i] = (sbyte)l;
            u |= l << (2 * i);
        }

        return u;
    }

    /// <summary>The packed 2-bit index of eight levels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int Iq2PackLevels(sbyte* L)
    {
        int u = 0;
        for (int i = 0; i < 8; ++i)
        {
            u |= L[i] << (2 * i);
        }

        return u;
    }

    /// <summary>The grid index of eight levels on the grid; ggml aborts for points off the grid.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Iq2OnGridIndex(int* map, sbyte* L)
    {
        int gridIndex = map[Iq2PackLevels(L)];
        if (gridIndex < 0)
        {
            throw new InvalidOperationException("iq2 quantization produced a point that is not on the grid.");
        }

        return gridIndex;
    }

    /// <summary>
    /// Sign handling of IQ2_XXS / IQ2_XS: |x| into <paramref name="xval"/> and the sign bits of eight values; for an odd count of negative
    /// values the one with the smallest weight x^2 keeps its sign flipped in xval (the 7-bit sign code implies even parity).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static byte Iq2EvenSigns(float* xb, float* weight, float* xval)
    {
        int nflip = 0;
        int s = 0;
        for (int i = 0; i < 8; ++i)
        {
            if (xb[i] >= 0)
            {
                xval[i] = xb[i];
            }
            else
            {
                xval[i] = -xb[i];
                ++nflip;
                s |= 1 << i;
            }
        }

        if (nflip % 2 != 0)
        {
            int imin = 0;
            float min = weight[0] * xb[0] * xb[0];
            for (int i = 1; i < 8; ++i)
            {
                float ax = weight[i] * xb[i] * xb[i];
                if (ax < min)
                {
                    min = ax;
                    imin = i;
                }
            }

            xval[imin] = -xval[imin];
            s ^= 1 << imin;
        }

        return (byte)(s & 127);
    }

    /// <summary>ggml's sumqx / sumq2 of levels L (values 2L+1) against xval with the given weights.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Iq2Sums(int n, float* weight, float* xval, sbyte* L, out float sumqx, out float sumq2)
    {
        sumqx = 0;
        sumq2 = 0;
        for (int i = 0; i < n; ++i)
        {
            float w = weight[i];
            float q = 2 * L[i] + 1;
            sumqx += w * xval[i] * q;
            sumq2 += w * q * q;
        }
    }

    /// <summary>The mean square of the 256 values of a super-block, as ggml's float sum / QK_K.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float SumX2Of256(float* x)
    {
        float sumx2 = 0;
        for (int i = 0; i < 256; ++i)
        {
            sumx2 += x[i] * x[i];
        }

        return sumx2;
    }

    /// <summary>ggml's quantize_iq2_xxs for one row of <paramref name="n"/> values (a multiple of 256); <paramref name="qw"/> is required.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2XxsRow(float* x, long n, byte* dst, float* qw)
    {
        const int kMaxQ = 3;
        const int blockBytes = 66;
        var tables = Iq2GridSearch.Xxs;
        float* scales = stackalloc float[8];
        float* weight = stackalloc float[32];
        float* xval = stackalloc float[32];
        float* waux = stackalloc float[32];
        sbyte* L = stackalloc sbyte[32];
        sbyte* laux = stackalloc sbyte[32];
        sbyte* lauxPrev = stackalloc sbyte[32];
        byte* blockSigns = stackalloc byte[4];
        uint* q2 = stackalloc uint[16];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbourLists = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                *(ushort*)y = Simd.FloatToHalf(0f);
                new Span<uint>(q2, 16).Clear();
                float maxScale = 0;
                float* xbl = x + 256 * ibl;
                float sigma2 = SumX2Of256(xbl) / 256;
                for (int ib = 0; ib < 8; ++ib)
                {
                    float* xb = xbl + 32 * ib;
                    float* qwb = qw + 256 * ibl + 32 * ib;
                    for (int i = 0; i < 32; ++i)
                    {
                        weight[i] = qwb[i] * MathF.Sqrt(sigma2 + xb[i] * xb[i]);
                    }

                    for (int i = 0; i < 32; ++i)
                    {
                        waux[i] = MathF.Sqrt(weight[i]);
                    }

                    for (int k = 0; k < 4; ++k)
                    {
                        blockSigns[k] = Iq2EvenSigns(xb + 8 * k, weight + 8 * k, xval + 8 * k);
                    }

                    float max = xval[0];
                    for (int i = 1; i < 32; ++i)
                    {
                        max = max > xval[i] ? max : xval[i];
                    }

                    if (max < GroupMaxEps)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    float scale = MakeQpQuants(32, kMaxQ + 1, xval, (byte*)L, weight);
                    float effMax = scale * kMaxQ;
                    if (effMax <= 0)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    float best = 0;
                    for (int iS = -6; iS <= 6; ++iS)
                    {
                        float id = (2 * kMaxQ - 1 + iS * 0.1f) / effMax;
                        float thisScale = 1 / id;
                        for (int k = 0; k < 4; ++k)
                        {
                            int u = Iq2Levels(xval + 8 * k, id, laux + 8 * k);
                            if (map[u] < 0)
                            {
                                Iq2FindBestNeighbour(neighbourLists - map[u] - 1, grid, xval + 8 * k, waux + 8 * k, thisScale, laux + 8 * k);
                            }
                        }

                        // ggml skips a candidate equal to the previous scale's: it cannot change the result.
                        if (iS > -6 && new ReadOnlySpan<byte>(laux, 32).SequenceEqual(new ReadOnlySpan<byte>(lauxPrev, 32)))
                        {
                            continue;
                        }

                        Buffer.MemoryCopy(laux, lauxPrev, 32, 32);
                        Iq2Sums(32, weight, xval, laux, out float sumqx, out float sumq2);
                        if (sumq2 > 0 && sumqx * sumqx > best * sumq2)
                        {
                            scale = sumqx / sumq2;
                            best = scale * sumqx;
                            Buffer.MemoryCopy(laux, L, 32, 32);
                        }
                    }

                    if (scale > 0)
                    {
                        float id = 1 / scale;
                        for (int k = 0; k < 4; ++k)
                        {
                            int u = Iq2Levels(xval + 8 * k, id, L + 8 * k);
                            if (map[u] < 0)
                            {
                                Iq2FindBestNeighbour(neighbourLists - map[u] - 1, grid, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                            }
                        }

                        Iq2Sums(32, weight, xval, L, out float sumqx, out float sumq2);
                        if (sumq2 > 0)
                        {
                            scale = sumqx / sumq2;
                        }
                    }

                    if (scale < 0)
                    {
                        scale = -scale;
                        for (int k = 0; k < 4; ++k)
                        {
                            blockSigns[k] = (byte)(~blockSigns[k] & 127);
                        }
                    }

                    for (int k = 0; k < 4; ++k)
                    {
                        int gridIndex = Iq2OnGridIndex(map, L + 8 * k);
                        q2[2 * ib + 0] |= (uint)gridIndex << (8 * k);
                        q2[2 * ib + 1] |= (uint)blockSigns[k] << (7 * k);
                    }

                    scales[ib] = scale;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    new Span<byte>(y + 2, 64).Clear();
                    continue;
                }

                float d = maxScale / 31;
                *(ushort*)y = Simd.FloatToHalf(d);
                float idd = 1 / d;
                for (int ib = 0; ib < 8; ++ib)
                {
                    int l = NearestInt(0.5f * (idd * scales[ib] - 1));
                    l = Math.Max(0, Math.Min(15, l));
                    q2[2 * ib + 1] |= (uint)l << 28;
                }

                Buffer.MemoryCopy(q2, y + 2, 64, 64);
            }
        }
    }

    /// <summary>ggml's quantize_iq2_xs for one row of <paramref name="n"/> values (a multiple of 256); <paramref name="qw"/> is required.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2XsRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockBytes = 74;
        var tables = Iq2GridSearch.Xs;
        ushort* q2 = stackalloc ushort[32];
        float* scales = stackalloc float[16];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbourLists = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                byte* yScales = y + 66;
                *(ushort*)y = Simd.FloatToHalf(0f);
                new Span<ushort>(q2, 32).Clear();
                new Span<byte>(yScales, 8).Clear();
                float* xbl = x + 256 * ibl;
                float sigma2 = SumX2Of256(xbl) / 256;
                float maxScale = 0;
                for (int ib = 0; ib < 16; ++ib)
                {
                    float scale = Iq2SixteenScale(xbl + 16 * ib, qw + 256 * ibl + 16 * ib, sigma2, false, grid, map, neighbourLists,
                        out int index0, out int index1, out int signs0, out int signs1);
                    if (scale == 0f && index0 < 0)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    q2[2 * ib + 0] = (ushort)(index0 | (signs0 << 9));
                    q2[2 * ib + 1] = (ushort)(index1 | (signs1 << 9));
                    scales[ib] = scale;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    new Span<byte>(y + 2, 64).Clear();
                    continue;
                }

                float d = maxScale / 31;
                *(ushort*)y = Simd.FloatToHalf(d);
                Iq2PackScales(scales, 1 / d, yScales);
                Buffer.MemoryCopy(q2, y + 2, 64, 64);
            }
        }
    }

    /// <summary>ggml's quantize_iq2_s for one row of <paramref name="n"/> values (a multiple of 256); <paramref name="qw"/> may be null.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void QuantizeIq2SRow(float* x, long n, byte* dst, float* qw)
    {
        const int blockBytes = 82;
        var tables = Iq2GridSearch.S;
        float* scales = stackalloc float[16];
        long nbl = n / 256;
        fixed (byte* grid = tables.Grid)
        fixed (int* map = tables.Map)
        fixed (ushort* neighbourLists = tables.Neighbours)
        {
            for (long ibl = 0; ibl < nbl; ++ibl)
            {
                byte* y = dst + ibl * blockBytes;
                byte* qs = y + 2;
                byte* qh = y + 66;
                new Span<byte>(y, blockBytes).Clear();
                *(ushort*)y = Simd.FloatToHalf(0f);
                float* xbl = x + 256 * ibl;
                float sigma2 = 2 * SumX2Of256(xbl) / 256;
                float maxScale = 0;
                for (int ib = 0; ib < 16; ++ib)
                {
                    float scale = Iq2SixteenScale(xbl + 16 * ib, qw != null ? qw + 256 * ibl + 16 * ib : null, sigma2, true, grid, map,
                        neighbourLists, out int index0, out int index1, out int signs0, out int signs1);
                    if (scale == 0f && index0 < 0)
                    {
                        scales[ib] = 0;
                        continue;
                    }

                    for (int k = 0; k < 2; ++k)
                    {
                        int gridIndex = k == 0 ? index0 : index1;
                        int i8 = 2 * ib + k;
                        qs[i8] = (byte)(gridIndex & 255);
                        qh[i8 / 4] |= (byte)((gridIndex >> 8) << (2 * (i8 % 4)));
                        qs[32 + i8] = (byte)(k == 0 ? signs0 : signs1);
                    }

                    scales[ib] = scale;
                    maxScale = maxScale > scale ? maxScale : scale;
                }

                if (maxScale == 0)
                {
                    continue;
                }

                float d = maxScale / 31;
                *(ushort*)y = Simd.FloatToHalf(d * 0.9875f);
                Iq2PackScales(scales, 1 / d, y + 74);
            }
        }
    }

    /// <summary>The 4-bit sub-block scales nearest_int(0.5 (id s - 1)) clamped to 0..15, two per byte (IQ2_XS / IQ2_S).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Iq2PackScales(float* scales, float id, byte* dst)
    {
        for (int ib = 0; ib < 16; ++ib)
        {
            int l = NearestInt(0.5f * (id * scales[ib] - 1));
            l = Math.Max(0, Math.Min(15, l));
            if (ib % 2 == 0)
            {
                dst[ib / 2] = (byte)l;
            }
            else
            {
                dst[ib / 2] |= (byte)(l << 4);
            }
        }
    }

    /// <summary>
    /// The shared 16-value sub-block search of quantize_row_iq2_xs_impl and quantize_row_iq2_s_impl: returns the sub-block scale and
    /// the two grid indices and sign codes. For a sub-block below the format's epsilon it returns 0 with <paramref name="index0"/> -1.
    /// IQ2_S (<paramref name="iq2S"/>) stores all eight sign bits, falls back to 0.25 sigma2 + x^2 weights without importance and
    /// uses its own epsilon; IQ2_XS keeps even sign parity.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Iq2SixteenScale(float* xb, float* qwb, float sigma2, bool iq2S, byte* grid, int* map, ushort* neighbourLists,
        out int index0, out int index1, out int signs0, out int signs1)
    {
        const int kMaxQ = 3;
        float* weight = stackalloc float[16];
        float* xval = stackalloc float[16];
        float* waux = stackalloc float[16];
        sbyte* L = stackalloc sbyte[16];
        sbyte* laux = stackalloc sbyte[16];
        sbyte* lauxPrev = stackalloc sbyte[16];
        bool* isOnGrid = stackalloc bool[2];
        bool* isOnGridAux = stackalloc bool[2];
        bool* isOnGridPrev = stackalloc bool[2];
        byte* blockSigns = stackalloc byte[2];
        index0 = -1;
        index1 = -1;
        signs0 = 0;
        signs1 = 0;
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
                weight[i] = 0.25f * sigma2 + xb[i] * xb[i];
            }
        }

        for (int i = 0; i < 16; ++i)
        {
            waux[i] = MathF.Sqrt(weight[i]);
        }

        for (int k = 0; k < 2; ++k)
        {
            if (iq2S)
            {
                int s = 0;
                for (int i = 0; i < 8; ++i)
                {
                    float v = xb[8 * k + i];
                    if (v >= 0)
                    {
                        xval[8 * k + i] = v;
                    }
                    else
                    {
                        xval[8 * k + i] = -v;
                        s |= 1 << i;
                    }
                }

                blockSigns[k] = (byte)s;
            }
            else
            {
                blockSigns[k] = Iq2EvenSigns(xb + 8 * k, weight + 8 * k, xval + 8 * k);
            }
        }

        float max = xval[0];
        for (int i = 1; i < 16; ++i)
        {
            max = max > xval[i] ? max : xval[i];
        }

        new Span<byte>(L, 16).Clear();
        if (max < (iq2S ? GroupMaxEpsIq2S : GroupMaxEps))
        {
            return 0;
        }

        float best = 0;
        float scale = max / (2 * kMaxQ - 1);
        isOnGrid[0] = true;
        isOnGrid[1] = true;
        for (int iS = -9; iS <= 9; ++iS)
        {
            float id = (2 * kMaxQ - 1 + iS * 0.1f) / max;
            float thisScale = 1 / id;
            for (int k = 0; k < 2; ++k)
            {
                int u = Iq2Levels(xval + 8 * k, id, laux + 8 * k);
                isOnGridAux[k] = true;
                if (map[u] < 0)
                {
                    isOnGridAux[k] = false;
                    Iq2FindBestNeighbour(neighbourLists - map[u] - 1, grid, xval + 8 * k, waux + 8 * k, thisScale, laux + 8 * k);
                }
            }

            // ggml skips a candidate equal to the previous scale's: it cannot change the result.
            if (iS > -9 && new ReadOnlySpan<byte>(laux, 16).SequenceEqual(new ReadOnlySpan<byte>(lauxPrev, 16)) &&
                isOnGridAux[0] == isOnGridPrev[0] && isOnGridAux[1] == isOnGridPrev[1])
            {
                continue;
            }

            Buffer.MemoryCopy(laux, lauxPrev, 16, 16);
            isOnGridPrev[0] = isOnGridAux[0];
            isOnGridPrev[1] = isOnGridAux[1];
            Iq2Sums(16, weight, xval, laux, out float sumqx, out float sumq2);
            if (sumq2 > 0 && sumqx * sumqx > best * sumq2)
            {
                scale = sumqx / sumq2;
                best = scale * sumqx;
                Buffer.MemoryCopy(laux, L, 16, 16);
                isOnGrid[0] = isOnGridAux[0];
                isOnGrid[1] = isOnGridAux[1];
            }
        }

        if ((!isOnGrid[0] || !isOnGrid[1]) && scale > 0)
        {
            float id = 1 / scale;
            for (int k = 0; k < 2; ++k)
            {
                if (isOnGrid[k])
                {
                    continue;
                }

                int u = Iq2Levels(xval + 8 * k, id, L + 8 * k);
                if (map[u] < 0)
                {
                    Iq2FindBestNeighbour(neighbourLists - map[u] - 1, grid, xval + 8 * k, waux + 8 * k, scale, L + 8 * k);
                }
            }

            Iq2Sums(16, weight, xval, L, out float sumqx, out float sumq2);
            if (sumq2 > 0)
            {
                scale = sumqx / sumq2;
            }
        }

        if (scale < 0)
        {
            scale = -scale;
            for (int k = 0; k < 2; ++k)
            {
                blockSigns[k] = iq2S ? (byte)~blockSigns[k] : (byte)(~blockSigns[k] & 127);
            }
        }

        index0 = Iq2OnGridIndex(map, L);
        index1 = Iq2OnGridIndex(map, L + 8);
        signs0 = blockSigns[0];
        signs1 = blockSigns[1];
        return scale;
    }
}
