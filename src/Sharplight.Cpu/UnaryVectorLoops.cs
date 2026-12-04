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

    /// <summary>
    /// The vector part of <see cref="UnaryKind.Erf"/>: the double-precision rational per lane (<see cref="ScalarMath.ErfV(Vector256{float})"/>).
    /// On NEON the last values (fewer than four) go through the same lanes on a padded copy, so a value's result does not depend on its
    /// position (#1446); on x86 they stay with the scalar <see cref="ScalarMath.ErfF"/>.
    /// </summary>
    public static long Erf(float* x, float* y, long n)
    {
        if (CpuIsa.Use256)
        {
            return Erf256(x, y, n);
        }

        if (!CpuIsa.UseNeon)
        {
            return 0;
        }

        long i = Erf128(x, y, n);
        if (i < n)
        {
            float* pad = stackalloc float[4];
            int rest = (int)(n - i);
            for (int j = 0; j < 4; j++)
            {
                pad[j] = j < rest ? x[i + j] : 0f;
            }

            Erf128(pad, pad, 4);
            for (int j = 0; j < rest; j++)
            {
                y[i + j] = pad[j];
            }
        }

        return n;
    }

    /// <summary>The 8-lane loop of <see cref="Erf"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Erf256(float* x, float* y, long n)
    {
        long i = 0;
        for (; i + 8 <= n; i += 8)
        {
            ScalarMath.ErfV(Vector256.Load(x + i)).Store(y + i);
        }

        return i;
    }

    /// <summary>The 4-lane (NEON) loop of <see cref="Erf"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Erf128(float* x, float* y, long n)
    {
        long i = 0;
        for (; i + 4 <= n; i += 4)
        {
            ScalarMath.ErfV(Vector128.Load(x + i)).Store(y + i);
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

    /// <summary>
    /// The vector part of <see cref="UnaryKind.Sigmoid"/>. One method per vector width: with all three loops in one method the JIT
    /// inlined the 512- and 256-bit <see cref="VectorExp.Exp(Vector512{float})"/> first, ran out of inline budget and called
    /// <c>Vec128.MultiplyAdd</c> and <c>Vector128.Store</c> out of line in the NEON loop (#1443, as <c>LaneUnaryLoops.Run128</c> in #1441).
    /// </summary>
    public static long Sigmoid(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            i = Sigmoid512(x, y, n);
        }

        if (CpuIsa.Use256)
        {
            return Sigmoid256(x, y, i, n);
        }

        return CpuIsa.UseNeon ? Sigmoid128(x, y, n) : i;
    }

    /// <summary>The 16-lane loop of <see cref="Sigmoid"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Sigmoid512(float* x, float* y, long n)
    {
        long i = 0;
        var one = Vector512<float>.One;
        for (; i + 16 <= n; i += 16)
        {
            (one / (one + VectorExp.Exp(-Vector512.Load(x + i)))).Store(y + i);
        }

        return i;
    }

    /// <summary>The 8-lane loop of <see cref="Sigmoid"/>, from <paramref name="i"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Sigmoid256(float* x, float* y, long i, long n)
    {
        var one = Vector256<float>.One;
        for (; i + 8 <= n; i += 8)
        {
            (one / (one + VectorExp.Exp(-Vector256.Load(x + i)))).Store(y + i);
        }

        return i;
    }

    /// <summary>The 4-lane (NEON) loop of <see cref="Sigmoid"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Sigmoid128(float* x, float* y, long n)
    {
        long i = 0;
        var one = Vector128<float>.One;
        for (; i + 4 <= n; i += 4)
        {
            (one / (one + VectorExp.Exp(-Vector128.Load(x + i)))).Store(y + i);
        }

        return i;
    }

    /// <summary>
    /// SiLU of eight lanes, x * sigmoid(x) from e = e^-|x| (<see cref="VectorExp.ExpNonPositive(Vector256{float})"/>, about half the
    /// instructions of <see cref="VectorExp.Exp(Vector256{float})"/>): x / (1 + e) for x &gt;= 0, x e / (1 + e) below (#376). Every SiLU
    /// caller (the op, the MoE gated activation, the GEMM epilogue) goes through these three, so their bits stay equal.
    /// Large |x| give x and -0 as before; NaN stays NaN, -∞ gives NaN (as x / (1 + e^-x) did).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SiluV(Vector256<float> x)
    {
        var e = VectorExp.ExpNonPositive(x | Vector256.Create(-0f));
        var numerator = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(x, Vector256<float>.Zero), x, x * e);
        return numerator / (Vector256<float>.One + e);
    }

    /// <summary>SiLU of four lanes, as <see cref="SiluV(Vector256{float})"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> SiluV(Vector128<float> x)
    {
        var e = VectorExp.ExpNonPositive(x | Vector128.Create(-0f));
        var numerator = Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(x, Vector128<float>.Zero), x, x * e);
        return numerator / (Vector128<float>.One + e);
    }

    /// <summary>SiLU of sixteen lanes, as <see cref="SiluV(Vector256{float})"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> SiluV(Vector512<float> x)
    {
        var e = VectorExp.ExpNonPositive(x | Vector512.Create(-0f));
        var numerator = Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(x, Vector512<float>.Zero), x, x * e);
        return numerator / (Vector512<float>.One + e);
    }

    /// <summary>The vector part of <see cref="UnaryKind.Silu"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static long Silu(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            for (; i + 16 <= n; i += 16)
            {
                SiluV(Vector512.Load(x + i)).Store(y + i);
            }
        }
        if (CpuIsa.Use256)
        {
            for (; i + 8 <= n; i += 8)
            {
                SiluV(Vector256.Load(x + i)).Store(y + i);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            for (; i + 4 <= n; i += 4)
            {
                SiluV(Vector128.Load(x + i)).Store(y + i);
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
        int end;
        if (CpuIsa.Use256)
        {
            end = cols & ~7;
            if (CpuIsa.Use512)
            {
                SiluRows512(y, ld, rows, end);
            }
            else
            {
                SiluRows256(y, ld, rows, end);
            }
        }
        else if (CpuIsa.UseNeon)
        {
            end = cols & ~3;
            SiluRows128(y, ld, rows, end);
        }
        else
        {
            for (int r = 0; r < rows; r++, y += ld)
            {
                for (int i = 0; i < cols; i++)
                {
                    y[i] = y[i] / (1f + VectorExp.Exp(-y[i]));
                }
            }

            return;
        }

        // The tails in a pass of their own: a call inside the vector loops makes the JIT spill the hoisted SiLU constants and
        // reload all of them on every vector (#376: 1.4x the time per value on 4x32 tiles).
        if (end < cols)
        {
            for (int r = 0; r < rows; r++, y += ld)
            {
                SiluTail(y, y, end, cols);
            }
        }
    }

    /// <summary>The vector part of <see cref="SiluRows"/> on AVX-512 hosts: <paramref name="end"/> is a multiple of 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SiluRows512(float* y, long ld, int rows, int end)
    {
        for (int r = 0; r < rows; r++, y += ld)
        {
            int i = 0;
            for (; i + 16 <= end; i += 16)
            {
                SiluV(Vector512.Load(y + i)).Store(y + i);
            }

            if (i < end)
            {
                SiluV(Vector256.Load(y + i)).Store(y + i);
            }
        }
    }

    /// <summary>The vector part of <see cref="SiluRows"/> on AVX2 hosts: <paramref name="end"/> is a multiple of 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SiluRows256(float* y, long ld, int rows, int end)
    {
        for (int r = 0; r < rows; r++, y += ld)
        {
            for (int i = 0; i < end; i += 8)
            {
                SiluV(Vector256.Load(y + i)).Store(y + i);
            }
        }
    }

    /// <summary>The vector part of <see cref="SiluRows"/> on NEON: <paramref name="end"/> is a multiple of 4.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SiluRows128(float* y, long ld, int rows, int end)
    {
        for (int r = 0; r < rows; r++, y += ld)
        {
            for (int i = 0; i < end; i += 4)
            {
                SiluV(Vector128.Load(y + i)).Store(y + i);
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
            SiluV(Vector256.Load(pad)).Store(pad);
        }
        else
        {
            SiluV(Vector128.Load(pad)).Store(pad);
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

    /// <summary>
    /// The vector part of <see cref="UnaryKind.Gelu"/>, 0.5 x (1 + erf(x / √2)) with the f32 erf (<see cref="ScalarMath.ErfFastV(Vector256{float})"/>):
    /// GELU error below 1e-6 for |x| ≤ 8 (5.9e-7 with the double erf); the double-precision erf cost a vit-base b8 forward ~11 ms in its
    /// 3072-wide GEMM epilogues (§163). One method per vector width (#1443, #1446). On NEON the last values (fewer than four) go through
    /// the same lanes on a padded copy, so a value's result does not depend on its position (GEMM epilogues run it per tile row); on x86
    /// they stay with the scalar double-erf tail of <see cref="ScalarMath.Unary"/>.
    /// </summary>
    public static long Gelu(float* x, float* y, long n)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            i = Gelu512(x, y, n);
        }

        if (CpuIsa.Use256)
        {
            return Gelu256(x, y, i, n);
        }

        if (!CpuIsa.UseNeon)
        {
            return i;
        }

        i = Gelu128(x, y, n);
        if (i < n)
        {
            float* pad = stackalloc float[4];
            int rest = (int)(n - i);
            for (int j = 0; j < 4; j++)
            {
                pad[j] = j < rest ? x[i + j] : 0f;
            }

            Gelu128(pad, pad, 4);
            for (int j = 0; j < rest; j++)
            {
                y[i + j] = pad[j];
            }
        }

        return n;
    }

    /// <summary>The 16-lane loop of <see cref="Gelu"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Gelu512(float* x, float* y, long n)
    {
        long i = 0;
        var half = Vector512.Create(0.5f);
        var one = Vector512<float>.One;
        var r2 = Vector512.Create(0.7071067811865476f);
        for (; i + 16 <= n; i += 16)
        {
            var v = Vector512.Load(x + i);
            (half * v * (one + ScalarMath.ErfFastV(v * r2))).Store(y + i);
        }

        return i;
    }

    /// <summary>The 8-lane loop of <see cref="Gelu"/>, from <paramref name="i"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Gelu256(float* x, float* y, long i, long n)
    {
        var half = Vector256.Create(0.5f);
        var one = Vector256<float>.One;
        var r2 = Vector256.Create(0.7071067811865476f);
        for (; i + 8 <= n; i += 8)
        {
            var v = Vector256.Load(x + i);
            (half * v * (one + ScalarMath.ErfFastV(v * r2))).Store(y + i);
        }

        return i;
    }

    /// <summary>The 4-lane (NEON) loop of <see cref="Gelu"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Gelu128(float* x, float* y, long n)
    {
        long i = 0;
        var half = Vector128.Create(0.5f);
        var one = Vector128<float>.One;
        var r2 = Vector128.Create(0.7071067811865476f);
        for (; i + 4 <= n; i += 4)
        {
            var v = Vector128.Load(x + i);
            (half * v * (one + ScalarMath.ErfFastV(v * r2))).Store(y + i);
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
