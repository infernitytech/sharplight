using System.Runtime.CompilerServices;
namespace Sharplight.Cpu;

// Decode-sized cached attention by key range (#369): a task takes one query token and a range of key positions for every KV head.
// The cache stores a position's rows of all KV heads next to each other ([ctx, hkv, d]), so the task reads one contiguous block
// per position (hkv · d values, 2 KiB for Qwen3-0.6B's f16 cache) instead of one d-sized row every hkv · d values per KV head.
// Strided per-head reads were fine while the cache stayed in L2 / L3 (the micro bench), but in a model the K / V rows of all layers
// come from DRAM, where the strided per-head streams are slower (benchmarks §194). Positions go in blocks of four: four dot products per
// query load (Dot4 / Dot4x2, which sum in another order than RowTask's Dot) and one accumulator pass per four value rows (Axpy4, the
// same bits as four Axpy calls). No software
// prefetch: the hardware prefetchers follow the contiguous stream (prefetching 4-16 positions ahead measured 5-10 % slower on x86).
internal sealed unsafe partial class AttentionOp
{
    /// <summary>Fewest keys per split of the by-position decode tasks (each split reads all KV heads of its keys).</summary>
    private const int MinKeysPerPositionSplit = KeyBlock;

    /// <summary>Positions the by-position decode tasks convert and use together (four dot products per query load, one accumulator pass per four values).</summary>
    private const int PositionBlock = 4;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PositionTask(int task)
    {
        int split = task % _splits;
        long t = task / _splits;
        int hkv = _hkv;
        int hq = _hq;
        int group = hq / hkv;
        int d = _d;
        int dv = _dv;
        VisibleKeys(t, out long f, out long e);
        f = Math.Max(f, split * _splitKeys);
        e = Math.Min(e, (split + 1) * _splitKeys);
        int n = (int)Math.Max(0, e - f);
        long kWidth = (long)hkv * d;
        long vWidth = (long)hkv * dv;
        long floats = (long)hq * d + PositionBlock * Math.Max(kWidth, vWidth) + (long)hq * n + (long)hq * dv + 2L * hq + 8;
        float* qs = (float*)ThreadScratch.Get(ThreadScratch.Worker, floats * sizeof(float));
        float* rows = qs + (long)hq * d;
        float* sc = rows + PositionBlock * Math.Max(kWidth, vWidth);
        float* o = sc + (long)hq * n;
        float* state = o + (long)hq * dv;
        float* dots = state + 2L * hq;
        for (int h = 0; h < hq; h++)
        {
            Simd.Scale(_q.F(t * hq + h), qs + (long)h * d, _scale, d);
        }

        long ks0 = _k.Strides[0];
        long vs0 = _v.Strides[0];
        float* mrow = MaskRow(t, 0);   // never batched (_byPosition), so the mask is not per head
        float** kr = stackalloc float*[PositionBlock];
        for (int j = 0; j < n; j += PositionBlock)
        {
            int c = Math.Min(PositionBlock, n - j);
            for (int b = 0; b < c; b++)
            {
                kr[b] = PositionRow(_k, _kHalf, rows + b * kWidth, (f + j + b) * ks0, kWidth);
            }

            if (c == PositionBlock)
            {
                for (int h = 0; h < hq; h++)
                {
                    long ko = (long)(h / group) * d;
                    if (group % 2 == 0)
                    {
                        Simd.Dot4x2(qs + (long)h * d, qs + (long)(h + 1) * d, kr[0] + ko, kr[1] + ko, kr[2] + ko, kr[3] + ko, d, dots);
                        new Span<float>(dots, 4).CopyTo(new Span<float>(sc + (long)h * n + j, 4));
                        new Span<float>(dots + 4, 4).CopyTo(new Span<float>(sc + (long)(h + 1) * n + j, 4));
                        h++;
                        continue;
                    }

                    Simd.Dot4(qs + (long)h * d, kr[0] + ko, kr[1] + ko, kr[2] + ko, kr[3] + ko, d, dots);
                    new Span<float>(dots, 4).CopyTo(new Span<float>(sc + (long)h * n + j, 4));
                }
            }
            else
            {
                for (int h = 0; h < hq; h++)
                {
                    long ko = (long)(h / group) * d;
                    for (int b = 0; b < c; b++)
                    {
                        sc[(long)h * n + j + b] = Simd.Dot(qs + (long)h * d, kr[b] + ko, d);
                    }
                }
            }

            if (mrow is not null)
            {
                for (int b = 0; b < c; b++)
                {
                    float bias = mrow[(f + j + b) * MaskColumnStride];
                    for (int h = 0; h < hq; h++)
                    {
                        sc[(long)h * n + j + b] += bias;
                    }
                }
            }
        }

        for (int h = 0; h < hq; h++)
        {
            bool sink = _sinks is not null && split == 0;
            float m = sink ? ((float*)_sinks!.P)[h * _sinks.Strides[0]] : float.NegativeInfinity;
            float* sr = sc + (long)h * n;
            m = MathF.Max(m, n > 0 ? Simd.Max(sr, n) : float.NegativeInfinity);
            float l = 0f;
            if (m != float.NegativeInfinity)
            {
                l = Simd.ExpShifted(sr, n, m) + (sink ? VectorExp.Exp(((float*)_sinks!.P)[h * _sinks.Strides[0]] - m) : 0f);
            }

            state[h] = m;
            state[hq + h] = l;
        }

        new Span<float>(o, hq * dv).Clear();
        for (int j = 0; j < n; j += PositionBlock)
        {
            int c = Math.Min(PositionBlock, n - j);
            for (int b = 0; b < c; b++)
            {
                kr[b] = PositionRow(_v, _vHalf, rows + b * vWidth, (f + j + b) * vs0, vWidth);
            }

            for (int h = 0; h < hq; h++)
            {
                long vo = (long)(h / group) * dv;
                float* oh = o + (long)h * dv;
                float* p = sc + (long)h * n + j;
                if (c == PositionBlock)
                {
                    Simd.Axpy4(oh, kr[0] + vo, kr[1] + vo, kr[2] + vo, kr[3] + vo, p, dv);
                    continue;
                }

                for (int b = 0; b < c; b++)
                {
                    Simd.Axpy(oh, kr[b] + vo, p[b], dv);
                }
            }
        }

        for (int h = 0; h < hq; h++)
        {
            float m = state[h];
            float l = state[hq + h];
            float* oh = o + (long)h * dv;
            if (_splits == 1)
            {
                Simd.Scale(oh, (float*)_y.P + (t * hq + h) * dv, l > 0f ? 1f / l : 0f, dv);
                continue;
            }

            // The by-head tasks' partial layout, which MergeSplits reads: task (KV head, token, split), lane = head in the group.
            int hk = h / group;
            long headTask = ((long)hk * _tokenBlocks + t) * _splits + split;
            float* pr = _partials + (headTask * group + h % group) * (dv + 2);
            pr[0] = m;
            pr[1] = l;
            Buffer.MemoryCopy(oh, pr + 2, dv * sizeof(float), dv * sizeof(float));
        }
    }

    /// <summary>All KV heads' rows of one position (<paramref name="width"/> values from element <paramref name="offset"/>) as f32.</summary>
    private static float* PositionRow(TRef cache, bool half, float* buffer, long offset, long width)
    {
        if (!half)
        {
            return (float*)cache.P + offset;
        }

        Simd.HalfToFloat((ushort*)cache.P + offset, buffer, width);
        return buffer;
    }
}
