using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>Scalar math helpers used by the elementwise kernels where the BCL has no equivalent (erf and friends).</summary>
internal static unsafe class ScalarMath
{
    /// <summary>erf in double precision (series for small |x|, continued fraction for the tail).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static double Erf(double x)
    {
        double ax = Math.Abs(x);
        double r;
        if (ax < 2.5)
        {
            // erf(x) = 2/sqrt(pi) * exp(-x^2) * sum_{n>=0} 2^n x^(2n+1) / (1*3*...*(2n+1))   (all terms positive)
            double x2 = ax * ax;
            double term = ax;
            double sum = ax;
            for (int n = 1; n < 200; n++)
            {
                term *= 2 * x2 / (2 * n + 1);
                sum += term;
                if (term < sum * 1e-17)
                {
                    break;
                }
            }
            r = 1.1283791670955126 * Math.Exp(-x2) * sum;
        }
        else if (ax > 6)
        {
            r = 1.0;
        }
        else
        {
            // erfc(x) = exp(-x^2)/sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...)))))
            double f = ax;
            for (int k = 80; k >= 1; k--)
            {
                f = ax + 0.5 * k / f;
            }

            r = 1.0 - Math.Exp(-ax * ax) / (1.7724538509055159 * f);
        }
        return x < 0 ? -r : r;
    }

    // Rational erf (Eigen/XLA style), max abs error ~1e-7 in f32; |x| is clamped where erf == +-1 to f32 precision.
    private const float ErfClamp = 3.832506856900711f;
    private const double A1 = -1.60960333262415e-02, A3 = -2.95459980854025e-03, A5 = -7.34990630326855e-04, A7 = -5.69250639462346e-05,
        A9 = -2.10102402082508e-06, A11 = 2.77068142495902e-08, A13 = -2.72614225801306e-10,
        B0 = -1.42647390514189e-02, B2 = -7.37332916720468e-03, B4 = -1.68282697438203e-03, B6 = -2.13374055278905e-04, B8 = -1.45660718464996e-05;

    // The rational is evaluated in double precision (f32 evaluation loses ~2e-7 to cancellation); the approximation error is ~9e-8.
    public static float ErfF(float x)
    {
        double xd = Math.Clamp((double)x, -ErfClamp, ErfClamp);
        double x2 = xd * xd;
        double p = A13;
        p = p * x2 + A11;
        p = p * x2 + A9;
        p = p * x2 + A7;
        p = p * x2 + A5;
        p = p * x2 + A3;
        p = p * x2 + A1;
        p *= xd;
        double q = B8;
        q = q * x2 + B6;
        q = q * x2 + B4;
        q = q * x2 + B2;
        q = q * x2 + B0;
        return (float)(p / q);
    }

    private static Vector256<double> ErfD(Vector256<double> x)
    {
        x = Vector256.Min(Vector256.Max(x, Vector256.Create((double)-ErfClamp)), Vector256.Create((double)ErfClamp));
        var x2 = x * x;
        var p = Vector256.Create((double)A13);
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A11));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A9));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A7));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A5));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A3));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((double)A1));
        p *= x;
        var q = Vector256.Create((double)B8);
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((double)B6));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((double)B4));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((double)B2));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((double)B0));
        return p / q;
    }

    public static Vector256<float> ErfV(Vector256<float> x) =>
        Vector256.Narrow(ErfD(Vector256.WidenLower(x)), ErfD(Vector256.WidenUpper(x)));

    /// <summary>The 128-bit form of <see cref="ErfD(Vector256{double})"/> (same operations per lane, same results).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<double> ErfD(Vector128<double> x)
    {
        x = Vector128.Min(Vector128.Max(x, Vector128.Create((double)-ErfClamp)), Vector128.Create((double)ErfClamp));
        var x2 = x * x;
        var p = Vector128.Create((double)A13);
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A11));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A9));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A7));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A5));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A3));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((double)A1));
        p *= x;
        var q = Vector128.Create((double)B8);
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((double)B6));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((double)B4));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((double)B2));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((double)B0));
        return p / q;
    }

    /// <summary>The 128-bit (NEON) form of <see cref="ErfV(Vector256{float})"/>: the rational in double per lane, same results (#1446).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> ErfV(Vector128<float> x) =>
        Vector128.Narrow(ErfD(Vector128.WidenLower(x)), ErfD(Vector128.WidenUpper(x)));

    /// <summary>
    /// The rational erf evaluated in f32 (FMA Horner, one f32 divide): absolute error ≤ 3e-7 against 1e-7 for <see cref="ErfV(Vector256{float})"/>,
    /// about 4x its throughput. Used where the result feeds a product that hides the difference (GELU).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> ErfFastV(Vector256<float> x)
    {
        x = Vector256.Min(Vector256.Max(x, Vector256.Create(-ErfClamp)), Vector256.Create(ErfClamp));
        var x2 = x * x;
        var p = Vector256.FusedMultiplyAdd(Vector256.Create((float)A13), x2, Vector256.Create((float)A11));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((float)A9));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((float)A7));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((float)A5));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((float)A3));
        p = Vector256.FusedMultiplyAdd(p, x2, Vector256.Create((float)A1));
        var q = Vector256.FusedMultiplyAdd(Vector256.Create((float)B8), x2, Vector256.Create((float)B6));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((float)B4));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((float)B2));
        q = Vector256.FusedMultiplyAdd(q, x2, Vector256.Create((float)B0));
        return p * x / q;
    }

    /// <summary>The 128-bit (NEON) form of <see cref="ErfFastV(Vector256{float})"/> (same operations per lane, same results; #1446).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> ErfFastV(Vector128<float> x)
    {
        x = Vector128.Min(Vector128.Max(x, Vector128.Create(-ErfClamp)), Vector128.Create(ErfClamp));
        var x2 = x * x;
        var p = Vector128.FusedMultiplyAdd(Vector128.Create((float)A13), x2, Vector128.Create((float)A11));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((float)A9));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((float)A7));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((float)A5));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((float)A3));
        p = Vector128.FusedMultiplyAdd(p, x2, Vector128.Create((float)A1));
        var q = Vector128.FusedMultiplyAdd(Vector128.Create((float)B8), x2, Vector128.Create((float)B6));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((float)B4));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((float)B2));
        q = Vector128.FusedMultiplyAdd(q, x2, Vector128.Create((float)B0));
        return p * x / q;
    }

    /// <summary>The 512-bit form of <see cref="ErfFastV(Vector256{float})"/> (same operations per lane, same results).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> ErfFastV(Vector512<float> x)
    {
        x = Vector512.Min(Vector512.Max(x, Vector512.Create(-ErfClamp)), Vector512.Create(ErfClamp));
        var x2 = x * x;
        var p = Vector512.FusedMultiplyAdd(Vector512.Create((float)A13), x2, Vector512.Create((float)A11));
        p = Vector512.FusedMultiplyAdd(p, x2, Vector512.Create((float)A9));
        p = Vector512.FusedMultiplyAdd(p, x2, Vector512.Create((float)A7));
        p = Vector512.FusedMultiplyAdd(p, x2, Vector512.Create((float)A5));
        p = Vector512.FusedMultiplyAdd(p, x2, Vector512.Create((float)A3));
        p = Vector512.FusedMultiplyAdd(p, x2, Vector512.Create((float)A1));
        var q = Vector512.FusedMultiplyAdd(Vector512.Create((float)B8), x2, Vector512.Create((float)B6));
        q = Vector512.FusedMultiplyAdd(q, x2, Vector512.Create((float)B4));
        q = Vector512.FusedMultiplyAdd(q, x2, Vector512.Create((float)B2));
        q = Vector512.FusedMultiplyAdd(q, x2, Vector512.Create((float)B0));
        return p * x / q;
    }

    // Vector prefixes of the simple unary kinds; each returns the number of elements done (the caller finishes the tail).
    // Relu selects instead of Max so NaN and -0 map to 0 exactly like the scalar loop.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long ReluVector(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                var v = Vector512.Load(x + i);
                Vector512.ConditionalSelect(Vector512.GreaterThan(v, Vector512<float>.Zero), v, Vector512<float>.Zero).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                Vector256.ConditionalSelect(Vector256.GreaterThan(v, Vector256<float>.Zero), v, Vector256<float>.Zero).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                Vector128.ConditionalSelect(Vector128.GreaterThan(v, Vector128<float>.Zero), v, Vector128<float>.Zero).Store(y + i);
            }
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Unary(UnaryKind k, float* x, float* y, long n, float scale, float bias)
    {
        long i = 0;
        switch (k)
        {
            case UnaryKind.Sin:
                for (; i < n; i++)
                {
                    y[i] = MathF.Sin(x[i]);
                }
                break;
            case UnaryKind.Cos:
                for (; i < n; i++)
                {
                    y[i] = MathF.Cos(x[i]);
                }
                break;
            case UnaryKind.Tan:
                for (; i < n; i++)
                {
                    y[i] = MathF.Tan(x[i]);
                }
                break;
            case UnaryKind.Asin:
                for (; i < n; i++)
                {
                    y[i] = MathF.Asin(x[i]);
                }
                break;
            case UnaryKind.Acos:
                for (; i < n; i++)
                {
                    y[i] = MathF.Acos(x[i]);
                }
                break;
            case UnaryKind.Atan:
                for (; i < n; i++)
                {
                    y[i] = MathF.Atan(x[i]);
                }
                break;
            case UnaryKind.Sinh:
                for (; i < n; i++)
                {
                    y[i] = MathF.Sinh(x[i]);
                }
                break;
            case UnaryKind.Cosh:
                for (; i < n; i++)
                {
                    y[i] = MathF.Cosh(x[i]);
                }
                break;
            case UnaryKind.Asinh:
                for (; i < n; i++)
                {
                    y[i] = MathF.Asinh(x[i]);
                }
                break;
            case UnaryKind.Acosh:
                for (; i < n; i++)
                {
                    y[i] = MathF.Acosh(x[i]);
                }
                break;
            case UnaryKind.Atanh:
                for (; i < n; i++)
                {
                    y[i] = MathF.Atanh(x[i]);
                }
                break;
            case UnaryKind.Floor:
                i = LaneUnaryLoops.Floor(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = MathF.Floor(x[i]);
                }
                break;
            case UnaryKind.Ceil:
                i = LaneUnaryLoops.Ceil(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = MathF.Ceiling(x[i]);
                }
                break;
            case UnaryKind.Round:
                i = LaneUnaryLoops.Round(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = MathF.Round(x[i], MidpointRounding.ToEven);
                }
                break;
            case UnaryKind.Sign:
                i = LaneUnaryLoops.Sign(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] > 0 ? 1f : x[i] < 0 ? -1f : x[i];
                }
                break; // NaN and +-0 propagate
            case UnaryKind.Softsign:
                i = LaneUnaryLoops.Softsign(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] / (1f + MathF.Abs(x[i]));
                }
                break;
            case UnaryKind.Mish:
                i = UnaryVectorLoops.Mish(x, y, n);
                for (; i < n; i++)
                {
                    float v = x[i];
                    y[i] = v * VectorActivations.Tanh(v > 20f ? v : (float)Math.Log(1.0 + Math.Exp(v)));
                }
                break;
            case UnaryKind.Elu:
                i = LaneUnaryLoops.Elu(x, y, n, scale);
                for (; i < n; i++)
                {
                    y[i] = x[i] >= 0 ? x[i] : scale * (VectorExp.Exp(x[i]) - 1f);
                }
                break;
            case UnaryKind.Celu:
                i = LaneUnaryLoops.Celu(x, y, n, scale);
                for (; i < n; i++)
                {
                    y[i] = MathF.Max(0f, x[i]) + MathF.Min(0f, scale * (VectorExp.Exp(x[i] / scale) - 1f));
                }
                break;
            case UnaryKind.Selu:
                i = LaneUnaryLoops.Selu(x, y, n, scale, bias);
                for (; i < n; i++)
                {
                    y[i] = x[i] > 0 ? bias * x[i] : bias * scale * (VectorExp.Exp(x[i]) - 1f);
                }
                break; // scale = alpha, bias = gamma
            case UnaryKind.LeakyRelu:
                i = LaneUnaryLoops.LeakyRelu(x, y, n, scale);
                for (; i < n; i++)
                {
                    y[i] = x[i] >= 0 ? x[i] : scale * x[i];
                }
                break;
            case UnaryKind.ThresholdedRelu:
                i = LaneUnaryLoops.ThresholdedRelu(x, y, n, scale);
                for (; i < n; i++)
                {
                    y[i] = x[i] > scale ? x[i] : 0f;
                }
                break;
            case UnaryKind.Not:
                i = LaneUnaryLoops.Not(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] != 0 ? 0f : 1f;
                }
                break;
            case UnaryKind.IsNaN:
                i = LaneUnaryLoops.IsNaN(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = float.IsNaN(x[i]) ? 1f : 0f;
                }
                break;
            case UnaryKind.IsInf:
                i = LaneUnaryLoops.IsInf(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = float.IsInfinity(x[i]) ? 1f : 0f;
                }
                break;
            case UnaryKind.Erf:
                i = UnaryVectorLoops.Erf(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = ErfF(x[i]);
                }

                break;
            case UnaryKind.HardSwish:
            {
                // x * clamp(x/6 + 0.5, 0, 1)
                const float a = 1f / 6f;
                if (CpuIsa.Use256)
                {
                    var av = Vector256.Create(a);
                    var hv = Vector256.Create(0.5f);
                    var zero = Vector256<float>.Zero;
                    var one = Vector256<float>.One;
                    for (; i + 8 <= n; i += 8)
                    {
                        var v = Vector256.Load(x + i);
                        (v * Vector256.Min(Vector256.Max(Vector256.FusedMultiplyAdd(v, av, hv), zero), one)).Store(y + i);
                    }
                }
                else if (CpuIsa.UseNeon)
                {
                    var av = Vector128.Create(a);
                    var hv = Vector128.Create(0.5f);
                    var zero = Vector128<float>.Zero;
                    var one = Vector128<float>.One;
                    for (; i + 4 <= n; i += 4)
                    {
                        var v = Vector128.Load(x + i);
                        (v * Vector128.Min(Vector128.Max(Vector128.FusedMultiplyAdd(v, av, hv), zero), one)).Store(y + i);
                    }
                }
                for (; i < n; i++)
                    {
                        y[i] = x[i] * Math.Clamp(x[i] * a + 0.5f, 0f, 1f);
                    }

                    break;
            }
            case UnaryKind.HardSigmoid:
                if (CpuIsa.Use256)
                {
                    var av = Vector256.Create(scale);
                    var bv = Vector256.Create(bias);
                    var zero = Vector256<float>.Zero;
                    var one = Vector256<float>.One;
                    for (; i + 8 <= n; i += 8)
                    {
                        Vector256.Min(Vector256.Max(Vector256.FusedMultiplyAdd(Vector256.Load(x + i), av, bv), zero), one).Store(y + i);
                    }
                }
                else if (CpuIsa.UseNeon)
                {
                    var av = Vector128.Create(scale);
                    var bv = Vector128.Create(bias);
                    var zero = Vector128<float>.Zero;
                    var one = Vector128<float>.One;
                    for (; i + 4 <= n; i += 4)
                    {
                        Vector128.Min(Vector128.Max(Vector128.FusedMultiplyAdd(Vector128.Load(x + i), av, bv), zero), one).Store(y + i);
                    }
                }
                for (; i < n; i++)
                {
                    y[i] = Math.Clamp(x[i] * scale + bias, 0f, 1f);
                }

                break;
            case UnaryKind.Clip:
                // scale = min, bias = max
                if (CpuIsa.Use256)
                {
                    var lo = Vector256.Create(scale);
                    var hi = Vector256.Create(bias);
                    for (; i + 8 <= n; i += 8)
                    {
                        Vector256.Min(Vector256.Max(Vector256.Load(x + i), lo), hi).Store(y + i);
                    }
                }
                else if (CpuIsa.UseNeon)
                {
                    var lo = Vector128.Create(scale);
                    var hi = Vector128.Create(bias);
                    for (; i + 4 <= n; i += 4)
                    {
                        Vector128.Min(Vector128.Max(Vector128.Load(x + i), lo), hi).Store(y + i);
                    }
                }
                for (; i < n; i++)
                {
                    y[i] = Math.Min(Math.Max(x[i], scale), bias);
                }

                break;
            case UnaryKind.Neg:
                i = ExactUnaryVectorLoops.Neg(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = -x[i];
                }
                break;
            case UnaryKind.Abs:
                i = ExactUnaryVectorLoops.Abs(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = MathF.Abs(x[i]);
                }
                break;
            case UnaryKind.Relu:
                i = ReluVector(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] > 0 ? x[i] : 0;
                }
                break;
            case UnaryKind.Square:
                i = ExactUnaryVectorLoops.Square(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] * x[i];
                }
                break;
            case UnaryKind.Recip:
                i = ExactUnaryVectorLoops.Recip(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = 1f / x[i];
                }
                break;
            case UnaryKind.Sqrt:
                i = ExactUnaryVectorLoops.Sqrt(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = MathF.Sqrt(x[i]);
                }
                break;
            case UnaryKind.Rsqrt:
                i = ExactUnaryVectorLoops.Rsqrt(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = 1f / MathF.Sqrt(x[i]);
                }
                break;
            case UnaryKind.Log:
                for (; i < n; i++)
                {
                    y[i] = MathF.Log(x[i]);
                }
                break;
            case UnaryKind.Scale:
                if (CpuIsa.Use256)
                {
                    var sv = Vector256.Create(scale);
                    var bv = Vector256.Create(bias);
                    for (; i + 8 <= n; i += 8)
                    {
                        Vector256.FusedMultiplyAdd(Vector256.Load(x + i), sv, bv).Store(y + i);
                    }
                }
                else if (CpuIsa.UseNeon)
                {
                    var sv = Vector128.Create(scale);
                    var bv = Vector128.Create(bias);
                    for (; i + 4 <= n; i += 4)
                    {
                        Vector128.FusedMultiplyAdd(Vector128.Load(x + i), sv, bv).Store(y + i);
                    }
                }
                for (; i < n; i++)
                {
                    y[i] = x[i] * scale + bias;
                }

                break;
            case UnaryKind.Exp:
                i = UnaryVectorLoops.Exp(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = VectorExp.Exp(x[i]);
                }

                break;
            case UnaryKind.Sigmoid:
                i = UnaryVectorLoops.Sigmoid(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = 1f / (1f + VectorExp.Exp(-x[i]));
                }

                break;
            case UnaryKind.Silu:
                i = UnaryVectorLoops.Silu(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = x[i] / (1f + VectorExp.Exp(-x[i]));
                }

                break;
            case UnaryKind.Tanh:
                i = UnaryVectorLoops.Tanh(x, y, n);
                for (; i < n; i++)
                {
                    y[i] = VectorActivations.Tanh(x[i]);
                }

                break;
            case UnaryKind.GeluTanh:
                // 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3))) = x * sigmoid(2u), u = sqrt(2/pi)(x + 0.044715 x^3)
                i = UnaryVectorLoops.GeluTanh(x, y, n);
                for (; i < n; i++)
                {
                    float v = x[i];
                    y[i] = 0.5f * v * (1f + VectorActivations.Tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                }
                break;
            case UnaryKind.Gelu:
                i = UnaryVectorLoops.Gelu(x, y, n);
                for (; i < n; i++)
                {
                    double v = x[i];
                    y[i] = (float)(0.5 * v * (1.0 + Erf(v * 0.7071067811865476)));
                }
                break;
            case UnaryKind.Softplus:
                i = UnaryVectorLoops.Softplus(x, y, n);
                for (; i < n; i++)
                {
                    float v = x[i];
                    // llama.cpp: x > 20 ? x : log1p(exp(x)); evaluated in double for log1p accuracy.
                    y[i] = v > 20f ? v : (float)Math.Log(1.0 + Math.Exp(v));
                }
                break;
        }
    }
}
