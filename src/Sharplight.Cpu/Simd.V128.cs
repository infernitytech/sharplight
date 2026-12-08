using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Generic 128-bit kernels of <see cref="Simd"/> for the <c>v128</c> tier without NEON: WebAssembly SIMD128 (#2092) and x86 without
/// AVX2. Unfused multiply and add: SIMD128 has no fused multiply-add, and <c>Vector128.FusedMultiplyAdd</c> would be emulated there.
/// </summary>
internal static unsafe partial class Simd
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Dot4V128(float* x, float* w0, float* w1, float* w2, float* w3, long n, ref long i, float* res)
    {
        var a0 = Vector128<float>.Zero;
        var a1 = a0;
        var a2 = a0;
        var a3 = a0;
        for (; i + 4 <= n; i += 4)
        {
            var xv = Vector128.Load(x + i);
            a0 += Vector128.Load(w0 + i) * xv;
            a1 += Vector128.Load(w1 + i) * xv;
            a2 += Vector128.Load(w2 + i) * xv;
            a3 += Vector128.Load(w3 + i) * xv;
        }

        res[0] = Vector128.Sum(a0);
        res[1] = Vector128.Sum(a1);
        res[2] = Vector128.Sum(a2);
        res[3] = Vector128.Sum(a3);
    }

    /// <summary>Two tokens of <see cref="Dot4V128"/>: each token's sums are bit-identical to its <see cref="Dot4V128"/> (#916).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Dot4x2V128(float* x0, float* x1, float* w0, float* w1, float* w2, float* w3, long n, ref long i, float* res)
    {
        var a0 = Vector128<float>.Zero;
        var a1 = a0;
        var a2 = a0;
        var a3 = a0;
        var c0 = a0;
        var c1 = a0;
        var c2 = a0;
        var c3 = a0;
        for (; i + 4 <= n; i += 4)
        {
            var xa = Vector128.Load(x0 + i);
            var xb = Vector128.Load(x1 + i);
            var v0 = Vector128.Load(w0 + i);
            var v1 = Vector128.Load(w1 + i);
            var v2 = Vector128.Load(w2 + i);
            var v3 = Vector128.Load(w3 + i);
            a0 += v0 * xa;
            c0 += v0 * xb;
            a1 += v1 * xa;
            c1 += v1 * xb;
            a2 += v2 * xa;
            c2 += v2 * xb;
            a3 += v3 * xa;
            c3 += v3 * xb;
        }

        res[0] = Vector128.Sum(a0);
        res[1] = Vector128.Sum(a1);
        res[2] = Vector128.Sum(a2);
        res[3] = Vector128.Sum(a3);
        res[4] = Vector128.Sum(c0);
        res[5] = Vector128.Sum(c1);
        res[6] = Vector128.Sum(c2);
        res[7] = Vector128.Sum(c3);
    }
}
