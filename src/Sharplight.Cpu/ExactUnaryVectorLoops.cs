using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Vector parts of the correctly rounded unary kernels of <see cref="ScalarMath.Unary"/> (|x|, -x, x², √x, 1/x, 1/√x) on every vector
/// tier, including the 128-bit one that Arm64 (NEON) and the x86 <c>v128</c> tier run. Each operation is a single IEEE operation per
/// element (or a correctly rounded square root followed by a division), so the results are bit-identical to the scalar loop on every
/// tier. Each method returns the index of the first value it left to the scalar tail.
/// </summary>
internal static unsafe class ExactUnaryVectorLoops
{
    /// <summary>The vector part of <see cref="UnaryKind.Abs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Abs(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                Vector512.Abs(Vector512.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                Vector256.Abs(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                Vector128.Abs(Vector128.Load(x + i)).Store(y + i);
            }
        }
        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Neg"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Neg(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                (-Vector512.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                (-Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                (-Vector128.Load(x + i)).Store(y + i);
            }
        }
        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Square"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Square(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                var v = Vector512.Load(x + i);
                (v * v).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                (v * v).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                (v * v).Store(y + i);
            }
        }
        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Sqrt"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Sqrt(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                Vector512.Sqrt(Vector512.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                Vector256.Sqrt(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                Vector128.Sqrt(Vector128.Load(x + i)).Store(y + i);
            }
        }
        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Recip"/> (a true division, not the approximate reciprocal instructions).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Recip(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                (Vector512<float>.One / Vector512.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                (Vector256<float>.One / Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                (Vector128<float>.One / Vector128.Load(x + i)).Store(y + i);
            }
        }
        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Rsqrt"/>: a correctly rounded square root, then a true division.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Rsqrt(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                (Vector512<float>.One / Vector512.Sqrt(Vector512.Load(x + i))).Store(y + i);
            }
        }
        else if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                (Vector256<float>.One / Vector256.Sqrt(Vector256.Load(x + i))).Store(y + i);
            }
        }
        else if (CpuIsa.Use128)
        {
            for (; i + 4 <= n; i += 4)
            {
                (Vector128<float>.One / Vector128.Sqrt(Vector128.Load(x + i))).Store(y + i);
            }
        }
        return i;
    }
}
