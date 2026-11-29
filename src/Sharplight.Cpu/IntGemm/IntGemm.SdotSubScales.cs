using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

// The sdot tiles on Q6_K chunks of the SubScales layout (#343): codes u - 32, int8 sub-block scales as int32 per 16 values and
// column, d per 32 values and column. Per 32 values both 16-value halves are summed by sdot, multiplied by their sub-block scale
// and added in int32 (|sum| <= 2 · 128 · 16 · 32 · 127 < 2^25), then converted and scaled once: y += float(sum) · d · dx.
// The float epilogue per 16 values with an offset term (Offsets layout) ran Q6_K at 82 / 151 GOP/s against 121 / 210 for
// group 32 on CI (int-tile notices, #307).
internal static unsafe partial class IntGemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelSdotSubScales4x1<TOps>(in Panels p, float* c, long ldc, bool acc)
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

        sbyte* aq = (sbyte*)p.Aq;
        sbyte* bq = (sbyte*)p.Bq;
        int* sc = (int*)p.Bb;
        for (int g = 0; g < p.Groups; g += 2)
        {
            var j0 = Vector128<int>.Zero;
            var j1 = Vector128<int>.Zero;
            var j2 = Vector128<int>.Zero;
            var j3 = Vector128<int>.Zero;
            for (int h = 0; h < 2; h++)
            {
                var i0 = Vector128<int>.Zero;
                var i1 = Vector128<int>.Zero;
                var i2 = Vector128<int>.Zero;
                var i3 = Vector128<int>.Zero;
                for (int s = 0; s < 4; s++)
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

                var s0 = Vector128.Load(sc + (g + h) * nr);
                j0 = TOps.MultiplyAdd(j0, i0, s0);
                j1 = TOps.MultiplyAdd(j1, i1, s0);
                j2 = TOps.MultiplyAdd(j2, i2, s0);
                j3 = TOps.MultiplyAdd(j3, i3, s0);
            }

            float* dx = p.Adx + g * MR;
            var d = Vector128.Load(p.Ba + g / 2 * nr);
            f0 = SdotScale(j0, d, dx[0], f0);
            f1 = SdotScale(j1, d, dx[1], f1);
            f2 = SdotScale(j2, d, dx[2], f2);
            f3 = SdotScale(j3, d, dx[3], f3);
        }

        f0.Store(c);
        f1.Store(c + ldc);
        f2.Store(c + 2 * ldc);
        f3.Store(c + 3 * ldc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void KernelSdotSubScales4x2<TOps>(in Panels p, float* c, long ldc, bool acc)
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

        sbyte* aq = (sbyte*)p.Aq;
        sbyte* bq = (sbyte*)p.Bq;
        int* sc = (int*)p.Bb;
        for (int g = 0; g < p.Groups; g += 2)
        {
            var j00 = Vector128<int>.Zero;
            var j01 = Vector128<int>.Zero;
            var j10 = Vector128<int>.Zero;
            var j11 = Vector128<int>.Zero;
            var j20 = Vector128<int>.Zero;
            var j21 = Vector128<int>.Zero;
            var j30 = Vector128<int>.Zero;
            var j31 = Vector128<int>.Zero;
            for (int h = 0; h < 2; h++)
            {
                var i00 = Vector128<int>.Zero;
                var i01 = Vector128<int>.Zero;
                var i10 = Vector128<int>.Zero;
                var i11 = Vector128<int>.Zero;
                var i20 = Vector128<int>.Zero;
                var i21 = Vector128<int>.Zero;
                var i30 = Vector128<int>.Zero;
                var i31 = Vector128<int>.Zero;
                for (int s = 0; s < 4; s++)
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

                var s0 = Vector128.Load(sc + (g + h) * nr);
                var s1 = Vector128.Load(sc + (g + h) * nr + 4);
                j00 = TOps.MultiplyAdd(j00, i00, s0);
                j01 = TOps.MultiplyAdd(j01, i01, s1);
                j10 = TOps.MultiplyAdd(j10, i10, s0);
                j11 = TOps.MultiplyAdd(j11, i11, s1);
                j20 = TOps.MultiplyAdd(j20, i20, s0);
                j21 = TOps.MultiplyAdd(j21, i21, s1);
                j30 = TOps.MultiplyAdd(j30, i30, s0);
                j31 = TOps.MultiplyAdd(j31, i31, s1);
            }

            float* dx = p.Adx + g * MR;
            var d0 = Vector128.Load(p.Ba + g / 2 * nr);
            var d1 = Vector128.Load(p.Ba + g / 2 * nr + 4);
            f00 = SdotScale(j00, d0, dx[0], f00);
            f01 = SdotScale(j01, d1, dx[0], f01);
            f10 = SdotScale(j10, d0, dx[1], f10);
            f11 = SdotScale(j11, d1, dx[1], f11);
            f20 = SdotScale(j20, d0, dx[2], f20);
            f21 = SdotScale(j21, d1, dx[2], f21);
            f30 = SdotScale(j30, d0, dx[3], f30);
            f31 = SdotScale(j31, d1, dx[3], f31);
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
}
