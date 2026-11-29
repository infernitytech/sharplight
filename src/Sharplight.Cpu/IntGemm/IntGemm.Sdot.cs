using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

// The Arm64 sdot tiles (#293): MR = 4 activation rows times one or two column vectors of 4. One 16-byte load per step holds the
// 4 activation values of all 4 rows ([K/4][MR] int32), which sdot by element reads lane by lane; the weight codes are signed bytes.
// Per group the int32 sums are converted and scaled as in the x86 tiles (IntGemm.Kernels.cs).
internal static unsafe partial class IntGemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelSdot4x1<TOps>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmSdotOps
    {
        const int nr = 4;
        Vector128<float> f0, f1, f2, f3;
        if (acc)
        {
            f0 = Vector128.Load(c);
            f1 = Vector128.Load(c + ldc);
            f2 = Vector128.Load(c + 2 * ldc);
            f3 = Vector128.Load(c + 3 * ldc);
        }
        else
        {
            f0 = f1 = f2 = f3 = Vector128<float>.Zero;
        }

        int steps = p.Group / 4;
        bool offsets = p.Layout == IntGemmChunkLayout.Offsets;
        sbyte* aq = (sbyte*)p.Aq;
        sbyte* bq = (sbyte*)p.Bq;
        for (int g = 0; g < p.Groups; g++)
        {
            var i0 = Vector128<int>.Zero;
            var i1 = Vector128<int>.Zero;
            var i2 = Vector128<int>.Zero;
            var i3 = Vector128<int>.Zero;
            for (int s = 0; s < steps; s++)
            {
                var a = Vector128.Load(aq);
                var b = Vector128.Load(bq);
                i0 = TOps.Dot(i0, b, a, 0);
                i1 = TOps.Dot(i1, b, a, 1);
                i2 = TOps.Dot(i2, b, a, 2);
                i3 = TOps.Dot(i3, b, a, 3);
                aq += 16;
                bq += 16;
            }

            float* dx = p.Adx + g * MR;
            float* gs = p.Ags + g * MR;
            var wa = Vector128.Load(p.Ba + g * nr);
            f0 = SdotScale(i0, wa, dx[0], f0);
            f1 = SdotScale(i1, wa, dx[1], f1);
            f2 = SdotScale(i2, wa, dx[2], f2);
            f3 = SdotScale(i3, wa, dx[3], f3);
            if (offsets)
            {
                var wb = Vector128.Load(p.Bb + g * nr);
                f0 = Vec128.MultiplyAdd(wb, Vector128.Create(gs[0]), f0);
                f1 = Vec128.MultiplyAdd(wb, Vector128.Create(gs[1]), f1);
                f2 = Vec128.MultiplyAdd(wb, Vector128.Create(gs[2]), f2);
                f3 = Vec128.MultiplyAdd(wb, Vector128.Create(gs[3]), f3);
            }
        }

        f0.Store(c);
        f1.Store(c + ldc);
        f2.Store(c + 2 * ldc);
        f3.Store(c + 3 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelSdot4x2<TOps>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmSdotOps
    {
        const int nr = 8;
        Vector128<float> f00, f01, f10, f11, f20, f21, f30, f31;
        if (acc)
        {
            f00 = Vector128.Load(c);
            f01 = Vector128.Load(c + 4);
            f10 = Vector128.Load(c + ldc);
            f11 = Vector128.Load(c + ldc + 4);
            f20 = Vector128.Load(c + 2 * ldc);
            f21 = Vector128.Load(c + 2 * ldc + 4);
            f30 = Vector128.Load(c + 3 * ldc);
            f31 = Vector128.Load(c + 3 * ldc + 4);
        }
        else
        {
            f00 = f01 = f10 = f11 = f20 = f21 = f30 = f31 = Vector128<float>.Zero;
        }

        int steps = p.Group / 4;
        bool offsets = p.Layout == IntGemmChunkLayout.Offsets;
        sbyte* aq = (sbyte*)p.Aq;
        sbyte* bq = (sbyte*)p.Bq;
        for (int g = 0; g < p.Groups; g++)
        {
            var i00 = Vector128<int>.Zero;
            var i01 = Vector128<int>.Zero;
            var i10 = Vector128<int>.Zero;
            var i11 = Vector128<int>.Zero;
            var i20 = Vector128<int>.Zero;
            var i21 = Vector128<int>.Zero;
            var i30 = Vector128<int>.Zero;
            var i31 = Vector128<int>.Zero;
            for (int s = 0; s < steps; s++)
            {
                var a = Vector128.Load(aq);
                var b0 = Vector128.Load(bq);
                var b1 = Vector128.Load(bq + 16);
                i00 = TOps.Dot(i00, b0, a, 0);
                i01 = TOps.Dot(i01, b1, a, 0);
                i10 = TOps.Dot(i10, b0, a, 1);
                i11 = TOps.Dot(i11, b1, a, 1);
                i20 = TOps.Dot(i20, b0, a, 2);
                i21 = TOps.Dot(i21, b1, a, 2);
                i30 = TOps.Dot(i30, b0, a, 3);
                i31 = TOps.Dot(i31, b1, a, 3);
                aq += 16;
                bq += 32;
            }

            float* dx = p.Adx + g * MR;
            float* gs = p.Ags + g * MR;
            var a0 = Vector128.Load(p.Ba + g * nr);
            var a1 = Vector128.Load(p.Ba + g * nr + 4);
            f00 = SdotScale(i00, a0, dx[0], f00);
            f01 = SdotScale(i01, a1, dx[0], f01);
            f10 = SdotScale(i10, a0, dx[1], f10);
            f11 = SdotScale(i11, a1, dx[1], f11);
            f20 = SdotScale(i20, a0, dx[2], f20);
            f21 = SdotScale(i21, a1, dx[2], f21);
            f30 = SdotScale(i30, a0, dx[3], f30);
            f31 = SdotScale(i31, a1, dx[3], f31);
            if (offsets)
            {
                var w0 = Vector128.Load(p.Bb + g * nr);
                var w1 = Vector128.Load(p.Bb + g * nr + 4);
                var s0 = Vector128.Create(gs[0]);
                var s1 = Vector128.Create(gs[1]);
                var s2 = Vector128.Create(gs[2]);
                var s3 = Vector128.Create(gs[3]);
                f00 = Vec128.MultiplyAdd(w0, s0, f00);
                f01 = Vec128.MultiplyAdd(w1, s0, f01);
                f10 = Vec128.MultiplyAdd(w0, s1, f10);
                f11 = Vec128.MultiplyAdd(w1, s1, f11);
                f20 = Vec128.MultiplyAdd(w0, s2, f20);
                f21 = Vec128.MultiplyAdd(w1, s2, f21);
                f30 = Vec128.MultiplyAdd(w0, s3, f30);
                f31 = Vec128.MultiplyAdd(w1, s3, f31);
            }
        }

        f00.Store(c);
        f01.Store(c + 4);
        f10.Store(c + ldc);
        f11.Store(c + ldc + 4);
        f20.Store(c + 2 * ldc);
        f21.Store(c + 2 * ldc + 4);
        f30.Store(c + 3 * ldc);
        f31.Store(c + 3 * ldc + 4);
    }

    /// <summary>
    /// One group of one row: <c>acc + float(sums) · a · dx</c> (the offset term <c>b · groupSum</c> follows where the chunk has
    /// offsets), in the x86 tiles' order.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> SdotScale(Vector128<int> sums, Vector128<float> a, float dx, Vector128<float> acc)
    {
        return Vec128.MultiplyAdd(Vector128.ConvertToSingle(sums), a * Vector128.Create(dx), acc);
    }
}
