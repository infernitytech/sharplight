using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The vector loops of the unary Clip / HardSigmoid / HardSwish (#1939): each clip goes through the <see cref="IVectorClip"/> that
/// <see cref="VectorClip.Choose(float, float)"/> picks once per call, so x86 clips with <c>vminps</c> / <c>vmaxps</c> (or not at all) wherever
/// that stores what the IEEE <c>Vector*.Min</c> / <c>Max</c> store. Each loop returns the first index it did not do (the caller's scalar tail).
/// </summary>
internal static unsafe class ClipLoops
{
    /// <summary>y = min(max(x, lo), hi) from 0.</summary>
    public static long Clip(float* x, float* y, long n, float lo, float hi) => Clip(x, y, n, lo, hi, VectorClip.Choose(lo, hi));

    /// <summary><see cref="Clip(float*, float*, long, float, float)"/> with the clip <paramref name="clip"/> (must be exact for lo, hi; tests compare the kinds).</summary>
    internal static long Clip(float* x, float* y, long n, float lo, float hi, ClipKind clip) => clip switch
    {
        ClipKind.Unbounded => Clip<NoClip>(x, y, n, lo, hi),
        ClipKind.Native => Clip<NativeClip>(x, y, n, lo, hi),
        ClipKind.NativeZero => Clip<NativeZeroClip>(x, y, n, lo, hi),
        _ => Clip<IeeeClip>(x, y, n, lo, hi),
    };

    /// <summary>y = min(max(fma(x, a, b), 0), 1) from 0 (HardSigmoid; FMA lanes as before #1939).</summary>
    public static long HardSigmoid(float* x, float* y, long n, float a, float b) => HardSigmoid(x, y, n, a, b, VectorClip.Choose(0f, 1f));

    /// <summary><see cref="HardSigmoid(float*, float*, long, float, float)"/> with the clip <paramref name="clip"/> (exact for [0, 1]).</summary>
    internal static long HardSigmoid(float* x, float* y, long n, float a, float b, ClipKind clip)
        => clip == ClipKind.NativeZero ? Hard<NativeZeroClip>(x, y, n, a, b, swish: false) : Hard<IeeeClip>(x, y, n, a, b, swish: false);

    /// <summary>y = x · min(max(fma(x, 1/6, 1/2), 0), 1) from 0 (HardSwish; FMA lanes as before #1939).</summary>
    public static long HardSwish(float* x, float* y, long n) => HardSwish(x, y, n, VectorClip.Choose(0f, 1f));

    /// <summary><see cref="HardSwish(float*, float*, long)"/> with the clip <paramref name="clip"/> (exact for [0, 1]).</summary>
    internal static long HardSwish(float* x, float* y, long n, ClipKind clip)
        => clip == ClipKind.NativeZero ? Hard<NativeZeroClip>(x, y, n, 1f / 6f, 0.5f, swish: true) : Hard<IeeeClip>(x, y, n, 1f / 6f, 0.5f, swish: true);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Clip<TClip>(float* x, float* y, long n, float lo, float hi)
        where TClip : struct, IVectorClip
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            var l = Vector512.Create(lo);
            var h = Vector512.Create(hi);
            for (; i + 16 <= n; i += 16)
            {
                TClip.Clip(Vector512.Load(x + i), l, h).Store(y + i);
            }
        }

        if (CpuIsa.Use256)
        {
            var l = Vector256.Create(lo);
            var h = Vector256.Create(hi);
            for (; i + 8 <= n; i += 8)
            {
                TClip.Clip(Vector256.Load(x + i), l, h).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var l = Vector128.Create(lo);
            var h = Vector128.Create(hi);
            for (; i + 4 <= n; i += 4)
            {
                TClip.Clip(Vector128.Load(x + i), l, h).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>HardSigmoid (<paramref name="swish"/> false) or HardSwish (true: times x) with the FMA + clip of the scalar math's vector paths.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Hard<TClip>(float* x, float* y, long n, float a, float b, bool swish)
        where TClip : struct, IVectorClip
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            var av = Vector512.Create(a);
            var bv = Vector512.Create(b);
            for (; i + 16 <= n; i += 16)
            {
                var v = Vector512.Load(x + i);
                var c = TClip.Clip(Vector512.FusedMultiplyAdd(v, av, bv), Vector512<float>.Zero, Vector512<float>.One);
                (swish ? v * c : c).Store(y + i);
            }
        }

        if (CpuIsa.Use256)
        {
            var av = Vector256.Create(a);
            var bv = Vector256.Create(b);
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                var c = TClip.Clip(Vector256.FusedMultiplyAdd(v, av, bv), Vector256<float>.Zero, Vector256<float>.One);
                (swish ? v * c : c).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var av = Vector128.Create(a);
            var bv = Vector128.Create(b);
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                var c = TClip.Clip(Vector128.FusedMultiplyAdd(v, av, bv), Vector128<float>.Zero, Vector128<float>.One);
                (swish ? v * c : c).Store(y + i);
            }
        }

        return i;
    }
}
