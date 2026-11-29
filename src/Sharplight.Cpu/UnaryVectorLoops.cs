using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The vector parts of the transcendental unary kernels of <see cref="ScalarMath.Unary"/>, one method each: inside one large method the
/// JIT runs out of inlining budget and calls <see cref="VectorExp"/> and <see cref="VectorActivations"/> out of line in the later cases
/// (SiLU took 34 instead of 6 µs per 8192 values). Each returns the index of the first value it left to the scalar tail.
/// </summary>
internal static unsafe class UnaryVectorLoops
{
    /// <summary>The vector part of <see cref="UnaryKind.Mish"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Mish(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                VectorActivations.Mish(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            for (; i + 4 <= n; i += 4)
            {
                VectorActivations.Mish(Vector128.Load(x + i)).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Erf"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Erf(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                ScalarMath.ErfV(Vector256.Load(x + i)).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Exp"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Exp(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                VectorExp.Exp(Vector512.Load(x + i)).Store(y + i);
            }
        }
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                VectorExp.Exp(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            for (; i + 4 <= n; i += 4)
            {
                VectorExp.Exp(Vector128.Load(x + i)).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Sigmoid"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Sigmoid(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            var one = Vector512<float>.One;
            for (; i + 16 <= n; i += 16)
            {
                (one / (one + VectorExp.Exp(-Vector512.Load(x + i)))).Store(y + i);
            }
        }
        if (CpuIsa.Use256)
        {
            var one = Vector256<float>.One;
            for (; i + 8 <= n; i += 8)
            {
                (one / (one + VectorExp.Exp(-Vector256.Load(x + i)))).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var one = Vector128<float>.One;
            for (; i + 4 <= n; i += 4)
            {
                (one / (one + VectorExp.Exp(-Vector128.Load(x + i)))).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Silu"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Silu(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            var one = Vector512<float>.One;
            for (; i + 16 <= n; i += 16)
            {
                var v = Vector512.Load(x + i);
                (v / (one + VectorExp.Exp(-v))).Store(y + i);
            }
        }
        if (CpuIsa.Use256)
        {
            var one = Vector256<float>.One;
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                (v / (one + VectorExp.Exp(-v))).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var one = Vector128<float>.One;
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                (v / (one + VectorExp.Exp(-v))).Store(y + i);
            }
        }

        return SiluTail(x, y, i, n);
    }

    /// <summary>
    /// SiLU in place over a strided block of <paramref name="rows"/> x <paramref name="cols"/> values (row stride <paramref name="ld"/>):
    /// a GEMM's output tiles in one call (#368). Every value gets the arithmetic of <see cref="Silu"/> plus the scalar tail of
    /// <see cref="ScalarMath.Unary"/>, so the result equals a per-row <see cref="ScalarMath.Unary"/> bit for bit; the per-row
    /// dispatch (epilogue checks, the unary switch, the vector loop's call and its tail call) was what made the per-tile epilogue of
    /// the 4x8 integer GEMM tiles cost 1.41x the matmul on Arm64.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SiluRows(float* y, long ld, int rows, int cols)
    {
        if (CpuIsa.Use256)
        {
            var one = Vector256<float>.One;
            var one512 = Vector512<float>.One;
            bool use512 = CpuIsa.Use512;
            for (int r = 0; r < rows; r++, y += ld)
            {
                int i = 0;
                if (use512)
                {
                    for (; i + 16 <= cols; i += 16)
                    {
                        var v = Vector512.Load(y + i);
                        (v / (one512 + VectorExp.Exp(-v))).Store(y + i);
                    }
                }

                for (; i + 8 <= cols; i += 8)
                {
                    var v = Vector256.Load(y + i);
                    (v / (one + VectorExp.Exp(-v))).Store(y + i);
                }

                if (i < cols)
                {
                    SiluTail(y, y, i, cols);
                }
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var one = Vector128<float>.One;
            for (int r = 0; r < rows; r++, y += ld)
            {
                int i = 0;
                for (; i + 4 <= cols; i += 4)
                {
                    var v = Vector128.Load(y + i);
                    (v / (one + VectorExp.Exp(-v))).Store(y + i);
                }

                if (i < cols)
                {
                    SiluTail(y, y, i, cols);
                }
            }
        }
        else
        {
            for (int r = 0; r < rows; r++, y += ld)
            {
                for (int i = 0; i < cols; i++)
                {
                    y[i] = y[i] / (1f + MathF.Exp(-y[i]));
                }
            }
        }
    }

    /// <summary>
    /// The last values of a vector <see cref="Silu"/> loop (fewer than a vector) through the same vector arithmetic on a padded copy, so
    /// every value gets the same result wherever a range starts or ends: the MoE gated activation runs SiLU on column ranges whose widths
    /// follow the thread count, and its outputs must equal the separate SiLU op's bit for bit (#294: on Arm64 the scalar
    /// <c>MathF.Exp</c> tail differed from the NEON lanes by an ulp). Returns <paramref name="n"/>, or <paramref name="i"/> without a vector tier.
    /// </summary>
    private static long SiluTail(float* x, float* y, long i, long n)
    {
        if (i >= n || !(CpuIsa.Use256 || CpuIsa.UseNeon))
        {
            return i;
        }

        float* pad = stackalloc float[8];
        int rest = (int)(n - i);
        for (int j = 0; j < 8; j++)
        {
            pad[j] = j < rest ? x[i + j] : 0f;
        }

        if (CpuIsa.Use256)
        {
            var v = Vector256.Load(pad);
            (v / (Vector256<float>.One + VectorExp.Exp(-v))).Store(pad);
        }
        else
        {
            var v = Vector128.Load(pad);
            (v / (Vector128<float>.One + VectorExp.Exp(-v))).Store(pad);
        }

        for (int j = 0; j < rest; j++)
        {
            y[i + j] = pad[j];
        }

        return n;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Tanh"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Tanh(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                VectorActivations.Tanh(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            for (; i + 4 <= n; i += 4)
            {
                VectorActivations.Tanh(Vector128.Load(x + i)).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.GeluTanh"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long GeluTanh(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use256)
        {
            var one = Vector256<float>.One;
            var c0 = Vector256.Create(0.7978845608028654f * 2f);
            var c1 = Vector256.Create(0.044715f);
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                var u = c0 * Vector256.FusedMultiplyAdd(c1 * v, v * v, v);
                (v / (one + VectorExp.Exp(-u))).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            var one = Vector128<float>.One;
            var c0 = Vector128.Create(0.7978845608028654f * 2f);
            var c1 = Vector128.Create(0.044715f);
            for (; i + 4 <= n; i += 4)
            {
                var v = Vector128.Load(x + i);
                var u = c0 * Vector128.FusedMultiplyAdd(c1 * v, v * v, v);
                (v / (one + VectorExp.Exp(-u))).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Gelu"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Gelu(float* x, float* y, long n)
    {
        // erf in f32 (ScalarMath.ErfFastV): GELU error below 1e-6 for |x| ≤ 8 (5.9e-7 with the double erf); the double-precision erf cost a vit-base b8 forward
        // ~11 ms in its 3072-wide GEMM epilogues (§163).
        long i = 0;
        if (CpuIsa.Use512)
        {
            var half = Vector512.Create(0.5f);
            var one = Vector512<float>.One;
            var r2 = Vector512.Create(0.7071067811865476f);
            for (; i + 16 <= n; i += 16)
            {
                var v = Vector512.Load(x + i);
                (half * v * (one + ScalarMath.ErfFastV(v * r2))).Store(y + i);
            }
        }

        if (CpuIsa.Use256)
        {
            var half = Vector256.Create(0.5f);
            var one = Vector256<float>.One;
            var r2 = Vector256.Create(0.7071067811865476f);
            for (; i + 8 <= n; i += 8)
            {
                var v = Vector256.Load(x + i);
                (half * v * (one + ScalarMath.ErfFastV(v * r2))).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>The vector part of <see cref="UnaryKind.Softplus"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Softplus(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                VectorActivations.Softplus(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            for (; i + 4 <= n; i += 4)
            {
                VectorActivations.Softplus(Vector128.Load(x + i)).Store(y + i);
            }
        }

        return i;
    }
}
