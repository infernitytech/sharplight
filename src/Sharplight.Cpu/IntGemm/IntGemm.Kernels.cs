using System.Runtime.CompilerServices;

namespace Sharplight.Cpu;

// The register tiles: MR = 4 activation rows times one or two column vectors. Per group of G values (16 or 32) the int32
// sums of G / 4 dot steps are converted once and scaled by the weight multiplier (per column) times the activation scale (per
// row); the offset term adds weight offset · activation group sum.
internal static unsafe partial class IntGemm
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel4x1<TOps, TI, TF>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmOps<TI, TF>
        where TI : struct
        where TF : struct
    {
        int nr = TOps.Lanes;
        int stepBytes = nr * 4;
        TF f0, f1, f2, f3;
        if (acc)
        {
            f0 = TOps.Load(c);
            f1 = TOps.Load(c + ldc);
            f2 = TOps.Load(c + 2 * ldc);
            f3 = TOps.Load(c + 3 * ldc);
        }
        else
        {
            f0 = f1 = f2 = f3 = default;
        }

        int steps = p.Group / 4;
        int* aq = p.Aq;
        byte* bq = p.Bq;
        byte* bs = p.Bs;
        for (int g = 0; g < p.Groups; g++)
        {
            var i0 = TOps.Zero;
            var i1 = TOps.Zero;
            var i2 = TOps.Zero;
            var i3 = TOps.Zero;
            for (int s = 0; s < steps; s++)
            {
                i0 = TOps.Dot(i0, bq, bs, aq[0]);
                i1 = TOps.Dot(i1, bq, bs, aq[1]);
                i2 = TOps.Dot(i2, bq, bs, aq[2]);
                i3 = TOps.Dot(i3, bq, bs, aq[3]);
                aq += MR;
                bq += stepBytes;
                bs += stepBytes;
            }

            float* dx = p.Adx + g * MR;
            float* gs = p.Ags + g * MR;
            var a = TOps.Load(p.Ba + g * nr);
            var b = TOps.Load(p.Bb + g * nr);
            f0 = TOps.Offset(b, gs[0], TOps.Scale(i0, a, dx[0], f0));
            f1 = TOps.Offset(b, gs[1], TOps.Scale(i1, a, dx[1], f1));
            f2 = TOps.Offset(b, gs[2], TOps.Scale(i2, a, dx[2], f2));
            f3 = TOps.Offset(b, gs[3], TOps.Scale(i3, a, dx[3], f3));
        }

        TOps.Store(c, f0);
        TOps.Store(c + ldc, f1);
        TOps.Store(c + 2 * ldc, f2);
        TOps.Store(c + 3 * ldc, f3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Kernel4x2<TOps, TI, TF>(in Panels p, float* c, long ldc, bool acc)
        where TOps : struct, IIntGemmOps<TI, TF>
        where TI : struct
        where TF : struct
    {
        int lanes = TOps.Lanes;
        int nr = 2 * lanes;
        int stepBytes = nr * 4;
        int half = lanes * 4;
        TF f00, f01, f10, f11, f20, f21, f30, f31;
        if (acc)
        {
            f00 = TOps.Load(c);
            f01 = TOps.Load(c + lanes);
            f10 = TOps.Load(c + ldc);
            f11 = TOps.Load(c + ldc + lanes);
            f20 = TOps.Load(c + 2 * ldc);
            f21 = TOps.Load(c + 2 * ldc + lanes);
            f30 = TOps.Load(c + 3 * ldc);
            f31 = TOps.Load(c + 3 * ldc + lanes);
        }
        else
        {
            f00 = f01 = f10 = f11 = f20 = f21 = f30 = f31 = default;
        }

        int steps = p.Group / 4;
        int* aq = p.Aq;
        byte* bq = p.Bq;
        byte* bs = p.Bs;
        for (int g = 0; g < p.Groups; g++)
        {
            var i00 = TOps.Zero;
            var i01 = TOps.Zero;
            var i10 = TOps.Zero;
            var i11 = TOps.Zero;
            var i20 = TOps.Zero;
            var i21 = TOps.Zero;
            var i30 = TOps.Zero;
            var i31 = TOps.Zero;
            for (int s = 0; s < steps; s++)
            {
                int x0 = aq[0];
                int x1 = aq[1];
                int x2 = aq[2];
                int x3 = aq[3];
                i00 = TOps.Dot(i00, bq, bs, x0);
                i01 = TOps.Dot(i01, bq + half, bs + half, x0);
                i10 = TOps.Dot(i10, bq, bs, x1);
                i11 = TOps.Dot(i11, bq + half, bs + half, x1);
                i20 = TOps.Dot(i20, bq, bs, x2);
                i21 = TOps.Dot(i21, bq + half, bs + half, x2);
                i30 = TOps.Dot(i30, bq, bs, x3);
                i31 = TOps.Dot(i31, bq + half, bs + half, x3);
                aq += MR;
                bq += stepBytes;
                bs += stepBytes;
            }

            float* dx = p.Adx + g * MR;
            float* gs = p.Ags + g * MR;
            var a0 = TOps.Load(p.Ba + g * nr);
            var a1 = TOps.Load(p.Ba + g * nr + lanes);
            var b0 = TOps.Load(p.Bb + g * nr);
            var b1 = TOps.Load(p.Bb + g * nr + lanes);
            f00 = TOps.Offset(b0, gs[0], TOps.Scale(i00, a0, dx[0], f00));
            f01 = TOps.Offset(b1, gs[0], TOps.Scale(i01, a1, dx[0], f01));
            f10 = TOps.Offset(b0, gs[1], TOps.Scale(i10, a0, dx[1], f10));
            f11 = TOps.Offset(b1, gs[1], TOps.Scale(i11, a1, dx[1], f11));
            f20 = TOps.Offset(b0, gs[2], TOps.Scale(i20, a0, dx[2], f20));
            f21 = TOps.Offset(b1, gs[2], TOps.Scale(i21, a1, dx[2], f21));
            f30 = TOps.Offset(b0, gs[3], TOps.Scale(i30, a0, dx[3], f30));
            f31 = TOps.Offset(b1, gs[3], TOps.Scale(i31, a1, dx[3], f31));
        }

        TOps.Store(c, f00);
        TOps.Store(c + lanes, f01);
        TOps.Store(c + ldc, f10);
        TOps.Store(c + ldc + lanes, f11);
        TOps.Store(c + 2 * ldc, f20);
        TOps.Store(c + 2 * ldc + lanes, f21);
        TOps.Store(c + 3 * ldc, f30);
        TOps.Store(c + 3 * ldc + lanes, f31);
    }
}
