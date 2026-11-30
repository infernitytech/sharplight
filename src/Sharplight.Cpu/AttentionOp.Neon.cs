using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

// The tiled attention's micro-kernels for the eight lanes of FloatLanes128x2 on Arm64 (#303). The broadcast form multiplies a
// lane vector by one scalar per key (score) or value column (PV), so every multiply-add pair needs a scalar load and a
// dup, which NEON issues on the vector pipes next to the FMAs. Here four key elements (or four value columns) come in one
// vector load and the multiply-adds take their factor by lane (fmla v.4s, v.4s, v.s[i]), as Gemm.Neon.cs does: the score
// kernel loads 16 vectors per 64 FMAs instead of 40 loads / dups per 64. The FMA chains and their order are those of the
// broadcast form, so the results are bit-identical to it.
internal sealed unsafe partial class AttentionOp
{
    /// <summary>Whether the 128-bit tier runs the by-lane kernels (NEON; on x86 only with <c>SHARPLIGHT_CPU_ATTENTION_LANE_FMA=emulate</c>).</summary>
    private static bool LaneFma =>
        CpuIsa.UseNeon ? DiagnosticSwitches.AttentionLaneFma != "0"
            : DiagnosticSwitches.AttentionLaneFma == "emulate" && CpuIsa.Use128 && !CpuIsa.Use256;

    /// <summary>acc + a * b[lane]: <c>fmla</c> by element on Arm64, a broadcast of the lane and a multiply-add elsewhere (the emulation).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Fmla(Vector128<float> acc, Vector128<float> a, Vector128<float> b, [ConstantExpected(Max = (byte)3)] byte lane)
    {
        if (AdvSimd.Arm64.IsSupported)
        {
            return AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(acc, a, b, lane);
        }

        return Vec128.MultiplyAdd(a, Vector128.Create(b.GetElement(lane)), acc);
    }

    /// <summary>
    /// <see cref="Scores{TL}"/> for eight lanes: sc[j][8] = sum_i qt[i][8] * k_j[i], eight keys at a time in sixteen accumulators,
    /// four elements of each key per load.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScoresLane8(float* qt, float* kb, long kStride, float* sc, int d, int keys)
    {
        for (int j = 0; j < keys; j += ScoreKeys)
        {
            float* k0 = kb + j * kStride;
            float* k1 = k0 + kStride;
            float* k2 = k1 + kStride;
            float* k3 = k2 + kStride;
            float* k4 = k3 + kStride;
            float* k5 = k4 + kStride;
            float* k6 = k5 + kStride;
            float* k7 = k6 + kStride;
            var a0 = Vector128<float>.Zero;
            var b0 = Vector128<float>.Zero;
            var a1 = Vector128<float>.Zero;
            var b1 = Vector128<float>.Zero;
            var a2 = Vector128<float>.Zero;
            var b2 = Vector128<float>.Zero;
            var a3 = Vector128<float>.Zero;
            var b3 = Vector128<float>.Zero;
            var a4 = Vector128<float>.Zero;
            var b4 = Vector128<float>.Zero;
            var a5 = Vector128<float>.Zero;
            var b5 = Vector128<float>.Zero;
            var a6 = Vector128<float>.Zero;
            var b6 = Vector128<float>.Zero;
            var a7 = Vector128<float>.Zero;
            var b7 = Vector128<float>.Zero;
            float* q = qt;
            nint i = 0;
            for (; i + 4 <= d; i += 4, q += 32)
            {
                var x0 = Vector128.Load(k0 + i);
                var x1 = Vector128.Load(k1 + i);
                var x2 = Vector128.Load(k2 + i);
                var x3 = Vector128.Load(k3 + i);
                var x4 = Vector128.Load(k4 + i);
                var x5 = Vector128.Load(k5 + i);
                var x6 = Vector128.Load(k6 + i);
                var x7 = Vector128.Load(k7 + i);

                var ql = Vector128.Load(q);
                var qh = Vector128.Load(q + 4);
                a0 = Fmla(a0, ql, x0, 0);
                b0 = Fmla(b0, qh, x0, 0);
                a1 = Fmla(a1, ql, x1, 0);
                b1 = Fmla(b1, qh, x1, 0);
                a2 = Fmla(a2, ql, x2, 0);
                b2 = Fmla(b2, qh, x2, 0);
                a3 = Fmla(a3, ql, x3, 0);
                b3 = Fmla(b3, qh, x3, 0);
                a4 = Fmla(a4, ql, x4, 0);
                b4 = Fmla(b4, qh, x4, 0);
                a5 = Fmla(a5, ql, x5, 0);
                b5 = Fmla(b5, qh, x5, 0);
                a6 = Fmla(a6, ql, x6, 0);
                b6 = Fmla(b6, qh, x6, 0);
                a7 = Fmla(a7, ql, x7, 0);
                b7 = Fmla(b7, qh, x7, 0);

                ql = Vector128.Load(q + 8);
                qh = Vector128.Load(q + 12);
                a0 = Fmla(a0, ql, x0, 1);
                b0 = Fmla(b0, qh, x0, 1);
                a1 = Fmla(a1, ql, x1, 1);
                b1 = Fmla(b1, qh, x1, 1);
                a2 = Fmla(a2, ql, x2, 1);
                b2 = Fmla(b2, qh, x2, 1);
                a3 = Fmla(a3, ql, x3, 1);
                b3 = Fmla(b3, qh, x3, 1);
                a4 = Fmla(a4, ql, x4, 1);
                b4 = Fmla(b4, qh, x4, 1);
                a5 = Fmla(a5, ql, x5, 1);
                b5 = Fmla(b5, qh, x5, 1);
                a6 = Fmla(a6, ql, x6, 1);
                b6 = Fmla(b6, qh, x6, 1);
                a7 = Fmla(a7, ql, x7, 1);
                b7 = Fmla(b7, qh, x7, 1);

                ql = Vector128.Load(q + 16);
                qh = Vector128.Load(q + 20);
                a0 = Fmla(a0, ql, x0, 2);
                b0 = Fmla(b0, qh, x0, 2);
                a1 = Fmla(a1, ql, x1, 2);
                b1 = Fmla(b1, qh, x1, 2);
                a2 = Fmla(a2, ql, x2, 2);
                b2 = Fmla(b2, qh, x2, 2);
                a3 = Fmla(a3, ql, x3, 2);
                b3 = Fmla(b3, qh, x3, 2);
                a4 = Fmla(a4, ql, x4, 2);
                b4 = Fmla(b4, qh, x4, 2);
                a5 = Fmla(a5, ql, x5, 2);
                b5 = Fmla(b5, qh, x5, 2);
                a6 = Fmla(a6, ql, x6, 2);
                b6 = Fmla(b6, qh, x6, 2);
                a7 = Fmla(a7, ql, x7, 2);
                b7 = Fmla(b7, qh, x7, 2);

                ql = Vector128.Load(q + 24);
                qh = Vector128.Load(q + 28);
                a0 = Fmla(a0, ql, x0, 3);
                b0 = Fmla(b0, qh, x0, 3);
                a1 = Fmla(a1, ql, x1, 3);
                b1 = Fmla(b1, qh, x1, 3);
                a2 = Fmla(a2, ql, x2, 3);
                b2 = Fmla(b2, qh, x2, 3);
                a3 = Fmla(a3, ql, x3, 3);
                b3 = Fmla(b3, qh, x3, 3);
                a4 = Fmla(a4, ql, x4, 3);
                b4 = Fmla(b4, qh, x4, 3);
                a5 = Fmla(a5, ql, x5, 3);
                b5 = Fmla(b5, qh, x5, 3);
                a6 = Fmla(a6, ql, x6, 3);
                b6 = Fmla(b6, qh, x6, 3);
                a7 = Fmla(a7, ql, x7, 3);
                b7 = Fmla(b7, qh, x7, 3);
            }

            for (; i < d; i++, q += 8)
            {
                var ql = Vector128.Load(q);
                var qh = Vector128.Load(q + 4);
                var x0 = Vector128.Create(k0[i]);
                var x1 = Vector128.Create(k1[i]);
                var x2 = Vector128.Create(k2[i]);
                var x3 = Vector128.Create(k3[i]);
                var x4 = Vector128.Create(k4[i]);
                var x5 = Vector128.Create(k5[i]);
                var x6 = Vector128.Create(k6[i]);
                var x7 = Vector128.Create(k7[i]);
                a0 = Vec128.MultiplyAdd(ql, x0, a0);
                b0 = Vec128.MultiplyAdd(qh, x0, b0);
                a1 = Vec128.MultiplyAdd(ql, x1, a1);
                b1 = Vec128.MultiplyAdd(qh, x1, b1);
                a2 = Vec128.MultiplyAdd(ql, x2, a2);
                b2 = Vec128.MultiplyAdd(qh, x2, b2);
                a3 = Vec128.MultiplyAdd(ql, x3, a3);
                b3 = Vec128.MultiplyAdd(qh, x3, b3);
                a4 = Vec128.MultiplyAdd(ql, x4, a4);
                b4 = Vec128.MultiplyAdd(qh, x4, b4);
                a5 = Vec128.MultiplyAdd(ql, x5, a5);
                b5 = Vec128.MultiplyAdd(qh, x5, b5);
                a6 = Vec128.MultiplyAdd(ql, x6, a6);
                b6 = Vec128.MultiplyAdd(qh, x6, b6);
                a7 = Vec128.MultiplyAdd(ql, x7, a7);
                b7 = Vec128.MultiplyAdd(qh, x7, b7);
            }

            float* s = sc + (long)j * 8;
            a0.Store(s);
            b0.Store(s + 4);
            a1.Store(s + 8);
            b1.Store(s + 12);
            a2.Store(s + 16);
            b2.Store(s + 20);
            a3.Store(s + 24);
            b3.Store(s + 28);
            a4.Store(s + 32);
            b4.Store(s + 36);
            a5.Store(s + 40);
            b5.Store(s + 44);
            a6.Store(s + 48);
            b6.Store(s + 52);
            a7.Store(s + 56);
            b7.Store(s + 60);
        }
    }

    /// <summary>
    /// <see cref="AccumulateValues{TL}"/> for eight lanes: ot[c][8] = alpha * ot[c][8] + sum_j p[j][8] * v_j[c], eight value columns
    /// at a time in sixteen accumulators, their four-column halves in one load each.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateValuesLane8(float* p, float* vb, long vStride, float* ot, float* alpha, int dv, int keys)
    {
        var al = Vector128.Load(alpha);
        var ah = Vector128.Load(alpha + 4);
        for (int c = 0; c < dv; c += ValueColumns)
        {
            float* o = ot + (long)c * 8;
            var a0 = Vector128.Load(o) * al;
            var b0 = Vector128.Load(o + 4) * ah;
            var a1 = Vector128.Load(o + 8) * al;
            var b1 = Vector128.Load(o + 12) * ah;
            var a2 = Vector128.Load(o + 16) * al;
            var b2 = Vector128.Load(o + 20) * ah;
            var a3 = Vector128.Load(o + 24) * al;
            var b3 = Vector128.Load(o + 28) * ah;
            var a4 = Vector128.Load(o + 32) * al;
            var b4 = Vector128.Load(o + 36) * ah;
            var a5 = Vector128.Load(o + 40) * al;
            var b5 = Vector128.Load(o + 44) * ah;
            var a6 = Vector128.Load(o + 48) * al;
            var b6 = Vector128.Load(o + 52) * ah;
            var a7 = Vector128.Load(o + 56) * al;
            var b7 = Vector128.Load(o + 60) * ah;
            float* v = vb + c;
            float* pj = p;
            for (int j = 0; j < keys; j++, v += vStride, pj += 8)
            {
                var pl = Vector128.Load(pj);
                var ph = Vector128.Load(pj + 4);
                var v0 = Vector128.Load(v);
                var v1 = Vector128.Load(v + 4);
                a0 = Fmla(a0, pl, v0, 0);
                b0 = Fmla(b0, ph, v0, 0);
                a1 = Fmla(a1, pl, v0, 1);
                b1 = Fmla(b1, ph, v0, 1);
                a2 = Fmla(a2, pl, v0, 2);
                b2 = Fmla(b2, ph, v0, 2);
                a3 = Fmla(a3, pl, v0, 3);
                b3 = Fmla(b3, ph, v0, 3);
                a4 = Fmla(a4, pl, v1, 0);
                b4 = Fmla(b4, ph, v1, 0);
                a5 = Fmla(a5, pl, v1, 1);
                b5 = Fmla(b5, ph, v1, 1);
                a6 = Fmla(a6, pl, v1, 2);
                b6 = Fmla(b6, ph, v1, 2);
                a7 = Fmla(a7, pl, v1, 3);
                b7 = Fmla(b7, ph, v1, 3);
            }

            a0.Store(o);
            b0.Store(o + 4);
            a1.Store(o + 8);
            b1.Store(o + 12);
            a2.Store(o + 16);
            b2.Store(o + 20);
            a3.Store(o + 24);
            b3.Store(o + 28);
            a4.Store(o + 32);
            b4.Store(o + 36);
            a5.Store(o + 40);
            b5.Store(o + 44);
            a6.Store(o + 48);
            b6.Store(o + 52);
            a7.Store(o + 56);
            b7.Store(o + 60);
        }
    }
}
