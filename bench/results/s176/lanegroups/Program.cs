using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace LaneGroups;

/// <summary>
/// The tiled attention kernels' inner loops (AttentionOp.Tiled.cs, d = 64, 32-key blocks) on raw <see cref="Vector512{T}"/>: one lane group
/// (16 query rows, 16 keys / 16 value columns per call) against two (32 rows, 8 keys / 8 columns, each broadcast feeding two FMAs).
/// K / V rows <c>KS</c> floats apart, <c>ROWS</c> rows cycled (env vars). Run: <c>dotnet run -c Release</c> pinned to one core.
/// </summary>
internal static unsafe class Program
{
    private const int D = 64;

    public static void Main()
    {
        int ks = int.Parse(Environment.GetEnvironmentVariable("KS") ?? "384");
        int rows = int.Parse(Environment.GetEnvironmentVariable("ROWS") ?? "1504");
        int blocks = rows / 32;
        float* q = Alloc(D * 32);
        float* sc = Alloc(32 * 32);
        float* ot = Alloc(D * 32);
        float* k = Alloc((long)rows * ks);
        float* v = Alloc((long)rows * ks);
        for (int i = 0; i < D * 32; i++)
        {
            q[i] = 0.001f * (i % 7);
        }

        for (long i = 0; i < (long)rows * ks; i++)
        {
            k[i] = 0.002f * (i % 5);
            v[i] = 0.001f * (i % 3);
        }

        const long Blocks = 100_000;
        double flops = 4.0 * 32 * 16 * D * Blocks;
        for (int rep = 0; rep < 6; rep++)
        {
            var sw = Stopwatch.StartNew();
            for (long r = 0; r < Blocks; r++)
            {
                long b = r % blocks * 32 * ks;
                One(q, k + b, ks, sc);
                One(q, k + b + 16 * ks, ks, sc + 256);
                ValuesOne(sc, v + b, ks, ot);
            }

            double one = sw.Elapsed.TotalSeconds;
            sw.Restart();
            for (long r = 0; r < Blocks / 2; r++)
            {
                long b = r % blocks * 32 * ks;
                for (int j = 0; j < 32; j += 8)
                {
                    Two(q, k + b + j * ks, ks, sc + j * 32);
                }

                ValuesTwo(sc, v + b, ks, ot);
            }

            double two = sw.Elapsed.TotalSeconds;
            Console.WriteLine($"scores + values, KS={ks} ROWS={rows}: one group {flops / one / 1e9:F1} GFLOP/s, two groups {flops / two / 1e9:F1} GFLOP/s");
        }
    }

    private static float* Alloc(long floats)
    {
        var p = (float*)NativeMemory.AlignedAlloc((nuint)(floats * sizeof(float)), 64);
        new Span<float>(p, (int)floats).Clear();
        return p;
    }

    /// <summary>Scores of 16 keys for 16 query rows (one 512-bit group).</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void One(float* qt, float* k0, nint s1, float* sc)
    {
        nint s2 = 2 * s1;
        nint s3 = 3 * s1;
        nint s4 = 4 * s1;
        nint s5 = 5 * s1;
        nint s6 = 6 * s1;
        nint s7 = 7 * s1;
        float* k8 = k0 + 8 * s1;
        var a0 = Vector512<float>.Zero;
        var a1 = Vector512<float>.Zero;
        var a2 = Vector512<float>.Zero;
        var a3 = Vector512<float>.Zero;
        var a4 = Vector512<float>.Zero;
        var a5 = Vector512<float>.Zero;
        var a6 = Vector512<float>.Zero;
        var a7 = Vector512<float>.Zero;
        var a8 = Vector512<float>.Zero;
        var a9 = Vector512<float>.Zero;
        var a10 = Vector512<float>.Zero;
        var a11 = Vector512<float>.Zero;
        var a12 = Vector512<float>.Zero;
        var a13 = Vector512<float>.Zero;
        var a14 = Vector512<float>.Zero;
        var a15 = Vector512<float>.Zero;
        for (float* q = qt, end = qt + D * 16; q < end; q += 16, k0++, k8++)
        {
            var qv = Vector512.Load(q);
            a0 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0)), a0);
            a1 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s1)), a1);
            a2 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s2)), a2);
            a3 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s3)), a3);
            a4 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s4)), a4);
            a5 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s5)), a5);
            a6 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s6)), a6);
            a7 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k0 + s7)), a7);
            a8 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8)), a8);
            a9 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s1)), a9);
            a10 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s2)), a10);
            a11 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s3)), a11);
            a12 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s4)), a12);
            a13 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s5)), a13);
            a14 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s6)), a14);
            a15 = Vector512.FusedMultiplyAdd(qv, Vector512.Create(*(k8 + s7)), a15);
        }

        a0.Store(sc + 0);
        a1.Store(sc + 16);
        a2.Store(sc + 32);
        a3.Store(sc + 48);
        a4.Store(sc + 64);
        a5.Store(sc + 80);
        a6.Store(sc + 96);
        a7.Store(sc + 112);
        a8.Store(sc + 128);
        a9.Store(sc + 144);
        a10.Store(sc + 160);
        a11.Store(sc + 176);
        a12.Store(sc + 192);
        a13.Store(sc + 208);
        a14.Store(sc + 224);
        a15.Store(sc + 240);
    }

    /// <summary>Scores of 8 keys for 32 query rows (two groups share each broadcast).</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void Two(float* qt, float* k0, nint s1, float* sc)
    {
        nint s2 = 2 * s1;
        nint s3 = 3 * s1;
        nint s4 = 4 * s1;
        nint s5 = 5 * s1;
        nint s6 = 6 * s1;
        nint s7 = 7 * s1;
        var a00 = Vector512<float>.Zero;
        var a01 = Vector512<float>.Zero;
        var a02 = Vector512<float>.Zero;
        var a03 = Vector512<float>.Zero;
        var a04 = Vector512<float>.Zero;
        var a05 = Vector512<float>.Zero;
        var a06 = Vector512<float>.Zero;
        var a07 = Vector512<float>.Zero;
        var a10 = Vector512<float>.Zero;
        var a11 = Vector512<float>.Zero;
        var a12 = Vector512<float>.Zero;
        var a13 = Vector512<float>.Zero;
        var a14 = Vector512<float>.Zero;
        var a15 = Vector512<float>.Zero;
        var a16 = Vector512<float>.Zero;
        var a17 = Vector512<float>.Zero;
        for (float* q = qt, end = qt + D * 32; q < end; q += 32, k0++)
        {
            var q0 = Vector512.Load(q);
            var q1 = Vector512.Load(q + 16);
            var b0 = Vector512.Create(*(k0));
            a00 = Vector512.FusedMultiplyAdd(q0, b0, a00);
            a10 = Vector512.FusedMultiplyAdd(q1, b0, a10);
            var b1 = Vector512.Create(*(k0 + s1));
            a01 = Vector512.FusedMultiplyAdd(q0, b1, a01);
            a11 = Vector512.FusedMultiplyAdd(q1, b1, a11);
            var b2 = Vector512.Create(*(k0 + s2));
            a02 = Vector512.FusedMultiplyAdd(q0, b2, a02);
            a12 = Vector512.FusedMultiplyAdd(q1, b2, a12);
            var b3 = Vector512.Create(*(k0 + s3));
            a03 = Vector512.FusedMultiplyAdd(q0, b3, a03);
            a13 = Vector512.FusedMultiplyAdd(q1, b3, a13);
            var b4 = Vector512.Create(*(k0 + s4));
            a04 = Vector512.FusedMultiplyAdd(q0, b4, a04);
            a14 = Vector512.FusedMultiplyAdd(q1, b4, a14);
            var b5 = Vector512.Create(*(k0 + s5));
            a05 = Vector512.FusedMultiplyAdd(q0, b5, a05);
            a15 = Vector512.FusedMultiplyAdd(q1, b5, a15);
            var b6 = Vector512.Create(*(k0 + s6));
            a06 = Vector512.FusedMultiplyAdd(q0, b6, a06);
            a16 = Vector512.FusedMultiplyAdd(q1, b6, a16);
            var b7 = Vector512.Create(*(k0 + s7));
            a07 = Vector512.FusedMultiplyAdd(q0, b7, a07);
            a17 = Vector512.FusedMultiplyAdd(q1, b7, a17);
        }

        a00.Store(sc + 0);
        a10.Store(sc + 16);
        a01.Store(sc + 32);
        a11.Store(sc + 48);
        a02.Store(sc + 64);
        a12.Store(sc + 80);
        a03.Store(sc + 96);
        a13.Store(sc + 112);
        a04.Store(sc + 128);
        a14.Store(sc + 144);
        a05.Store(sc + 160);
        a15.Store(sc + 176);
        a06.Store(sc + 192);
        a16.Store(sc + 208);
        a07.Store(sc + 224);
        a17.Store(sc + 240);
    }

    /// <summary>ot[c][16] += sum_j p[j][16] * v[j][c] over 32 keys, 16 columns at a time.</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ValuesOne(float* p, float* vb, nint vs, float* ot)
    {
        for (int c = 0; c < D; c += 16)
        {
            float* o = ot + c * 16;
            float* v = vb + c;
            var o0 = Vector512.Load(o + 0);
            var o1 = Vector512.Load(o + 16);
            var o2 = Vector512.Load(o + 32);
            var o3 = Vector512.Load(o + 48);
            var o4 = Vector512.Load(o + 64);
            var o5 = Vector512.Load(o + 80);
            var o6 = Vector512.Load(o + 96);
            var o7 = Vector512.Load(o + 112);
            var o8 = Vector512.Load(o + 128);
            var o9 = Vector512.Load(o + 144);
            var o10 = Vector512.Load(o + 160);
            var o11 = Vector512.Load(o + 176);
            var o12 = Vector512.Load(o + 192);
            var o13 = Vector512.Load(o + 208);
            var o14 = Vector512.Load(o + 224);
            var o15 = Vector512.Load(o + 240);
            float* pj = p;
            for (int j = 0; j < 32; j++, v += vs, pj += 16)
            {
                var pv = Vector512.Load(pj);
                o0 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[0]), o0);
                o1 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[1]), o1);
                o2 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[2]), o2);
                o3 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[3]), o3);
                o4 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[4]), o4);
                o5 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[5]), o5);
                o6 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[6]), o6);
                o7 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[7]), o7);
                o8 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[8]), o8);
                o9 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[9]), o9);
                o10 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[10]), o10);
                o11 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[11]), o11);
                o12 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[12]), o12);
                o13 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[13]), o13);
                o14 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[14]), o14);
                o15 = Vector512.FusedMultiplyAdd(pv, Vector512.Create(v[15]), o15);
            }

            o0.Store(o + 0);
            o1.Store(o + 16);
            o2.Store(o + 32);
            o3.Store(o + 48);
            o4.Store(o + 64);
            o5.Store(o + 80);
            o6.Store(o + 96);
            o7.Store(o + 112);
            o8.Store(o + 128);
            o9.Store(o + 144);
            o10.Store(o + 160);
            o11.Store(o + 176);
            o12.Store(o + 192);
            o13.Store(o + 208);
            o14.Store(o + 224);
            o15.Store(o + 240);
        }
    }

    /// <summary>ot[c][32] += sum_j p[j][32] * v[j][c] over 32 keys, 8 columns at a time (two groups share each broadcast).</summary>
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void ValuesTwo(float* p, float* vb, nint vs, float* ot)
    {
        for (int c = 0; c < D; c += 8)
        {
            float* o = ot + c * 32;
            float* v = vb + c;
            var o00 = Vector512.Load(o + 0);
            var o10 = Vector512.Load(o + 16);
            var o01 = Vector512.Load(o + 32);
            var o11 = Vector512.Load(o + 48);
            var o02 = Vector512.Load(o + 64);
            var o12 = Vector512.Load(o + 80);
            var o03 = Vector512.Load(o + 96);
            var o13 = Vector512.Load(o + 112);
            var o04 = Vector512.Load(o + 128);
            var o14 = Vector512.Load(o + 144);
            var o05 = Vector512.Load(o + 160);
            var o15 = Vector512.Load(o + 176);
            var o06 = Vector512.Load(o + 192);
            var o16 = Vector512.Load(o + 208);
            var o07 = Vector512.Load(o + 224);
            var o17 = Vector512.Load(o + 240);
            float* pj = p;
            for (int j = 0; j < 32; j++, v += vs, pj += 32)
            {
                var p0 = Vector512.Load(pj);
                var p1 = Vector512.Load(pj + 16);
                var b0 = Vector512.Create(v[0]);
                o00 = Vector512.FusedMultiplyAdd(p0, b0, o00);
                o10 = Vector512.FusedMultiplyAdd(p1, b0, o10);
                var b1 = Vector512.Create(v[1]);
                o01 = Vector512.FusedMultiplyAdd(p0, b1, o01);
                o11 = Vector512.FusedMultiplyAdd(p1, b1, o11);
                var b2 = Vector512.Create(v[2]);
                o02 = Vector512.FusedMultiplyAdd(p0, b2, o02);
                o12 = Vector512.FusedMultiplyAdd(p1, b2, o12);
                var b3 = Vector512.Create(v[3]);
                o03 = Vector512.FusedMultiplyAdd(p0, b3, o03);
                o13 = Vector512.FusedMultiplyAdd(p1, b3, o13);
                var b4 = Vector512.Create(v[4]);
                o04 = Vector512.FusedMultiplyAdd(p0, b4, o04);
                o14 = Vector512.FusedMultiplyAdd(p1, b4, o14);
                var b5 = Vector512.Create(v[5]);
                o05 = Vector512.FusedMultiplyAdd(p0, b5, o05);
                o15 = Vector512.FusedMultiplyAdd(p1, b5, o15);
                var b6 = Vector512.Create(v[6]);
                o06 = Vector512.FusedMultiplyAdd(p0, b6, o06);
                o16 = Vector512.FusedMultiplyAdd(p1, b6, o16);
                var b7 = Vector512.Create(v[7]);
                o07 = Vector512.FusedMultiplyAdd(p0, b7, o07);
                o17 = Vector512.FusedMultiplyAdd(p1, b7, o17);
            }

            o00.Store(o + 0);
            o10.Store(o + 16);
            o01.Store(o + 32);
            o11.Store(o + 48);
            o02.Store(o + 64);
            o12.Store(o + 80);
            o03.Store(o + 96);
            o13.Store(o + 112);
            o04.Store(o + 128);
            o14.Store(o + 144);
            o05.Store(o + 160);
            o15.Store(o + 176);
            o06.Store(o + 192);
            o16.Store(o + 208);
            o07.Store(o + 224);
            o17.Store(o + 240);
        }
    }
}
