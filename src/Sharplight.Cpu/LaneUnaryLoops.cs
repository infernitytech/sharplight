using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// Vector parts of the remaining unary kinds of <see cref="ScalarMath.Unary"/> on every vector tier (512 / 256 bits, and 128 bits for Arm64
/// NEON and the x86 <c>v128</c> tier). The exact kinds (Sign, Floor / Ceil / Round, Softsign, LeakyRelu, ThresholdedRelu, IsNaN / IsInf, Not)
/// are single IEEE operations, comparisons and selects per element in the scalar loop's order, so they give its bits on every tier
/// (<c>ExactUnaryVectorTests</c>). The ELU family uses <see cref="VectorExp"/> (within 2 ulp of e^x; its 128-bit form multiplies and adds
/// separately on an SSE-only host instead of emulating FMA, so it is gated on <see cref="CpuIsa.Use128"/> as well).
/// Each method returns the index of the first value it left to the scalar tail.
/// </summary>
internal static unsafe class LaneUnaryLoops
{
    // One fully optimized loop per vector width: a single method with all three loops ran out of the JIT's inline budget after the 512- and
    // 256-bit Apply (with VectorExp inlined), so the 128-bit Apply of the ELU family stayed a call per four lanes, to a callee that tiered
    // compilation had left at Tier0 (VectorExp.Exp not inlined, every value through the stack): Elu ran ~3x slower than the exp alone on
    // Arm64 (#1441).
    private static long Run<TOp>(float* x, float* y, long n, TOp op) where TOp : struct, ILaneUnary
    {
        if (CpuIsa.Use512)
        {
            return Run512(x, y, n, op);
        }

        if (CpuIsa.Use256)
        {
            return Run256(x, y, n, op);
        }

        return CpuIsa.Use128 && op.Has128 ? Run128(x, y, n, op) : 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Run512<TOp>(float* x, float* y, long n, TOp op) where TOp : struct, ILaneUnary
    {
        long i = 0;
        for (; i + 16 <= n; i += 16)
        {
            op.Apply(Vector512.Load(x + i)).Store(y + i);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Run256<TOp>(float* x, float* y, long n, TOp op) where TOp : struct, ILaneUnary
    {
        long i = 0;
        for (; i + 8 <= n; i += 8)
        {
            op.Apply(Vector256.Load(x + i)).Store(y + i);
        }
        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Run128<TOp>(float* x, float* y, long n, TOp op) where TOp : struct, ILaneUnary
    {
        long i = 0;
        for (; i + 4 <= n; i += 4)
        {
            op.Apply(Vector128.Load(x + i)).Store(y + i);
        }
        return i;
    }

    // Vector128.Floor / Ceiling / Round are one instruction with SSE4.1 (roundps) or NEON (frintm / frintp / frintn); plain SSE2 would
    // run them per lane in software.
    private static bool HasRound128 => Sse41.IsSupported || AdvSimd.Arm64.IsSupported;

    public static long Sign(float* x, float* y, long n) => Run(x, y, n, default(SignOp));

    public static long Floor(float* x, float* y, long n) => Run(x, y, n, default(FloorOp));

    public static long Ceil(float* x, float* y, long n) => Run(x, y, n, default(CeilOp));

    public static long Round(float* x, float* y, long n) => Run(x, y, n, default(RoundOp));

    public static long Softsign(float* x, float* y, long n) => Run(x, y, n, default(SoftsignOp));

    public static long LeakyRelu(float* x, float* y, long n, float alpha) => Run(x, y, n, new LeakyReluOp(alpha));

    public static long ThresholdedRelu(float* x, float* y, long n, float alpha) => Run(x, y, n, new ThresholdedReluOp(alpha));

    public static long IsNaN(float* x, float* y, long n) => Run(x, y, n, default(IsNaNOp));

    public static long IsInf(float* x, float* y, long n) => Run(x, y, n, default(IsInfOp));

    public static long Not(float* x, float* y, long n) => Run(x, y, n, default(NotOp));

    /// <summary>x ≥ 0 ? x : alpha (e^x - 1).</summary>
    public static long Elu(float* x, float* y, long n, float alpha) => Run(x, y, n, new EluOp(alpha, 1f, true));

    /// <summary>x &gt; 0 ? gamma x : gamma alpha (e^x - 1) (the scalar loop's (gamma alpha) product first).</summary>
    public static long Selu(float* x, float* y, long n, float alpha, float gamma) => Run(x, y, n, new EluOp(gamma * alpha, gamma, false));

    /// <summary>max(0, x) + min(0, alpha (e^(x / alpha) - 1)).</summary>
    public static long Celu(float* x, float* y, long n, float alpha) => Run(x, y, n, new CeluOp(alpha));

    /// <summary>x &gt; 0 ? 1 : x &lt; 0 ? -1 : x (NaN and ±0 propagate).</summary>
    private readonly struct SignOp : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.GreaterThan(x, Vector512<float>.Zero), Vector512<float>.One,
            Vector512.ConditionalSelect(Vector512.LessThan(x, Vector512<float>.Zero), Vector512.Create(-1f), x));

        public Vector256<float> Apply(Vector256<float> x) => Vector256.ConditionalSelect(Vector256.GreaterThan(x, Vector256<float>.Zero), Vector256<float>.One,
            Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256<float>.Zero), Vector256.Create(-1f), x));

        public Vector128<float> Apply(Vector128<float> x) => Vector128.ConditionalSelect(Vector128.GreaterThan(x, Vector128<float>.Zero), Vector128<float>.One,
            Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128<float>.Zero), Vector128.Create(-1f), x));
    }

    private readonly struct FloorOp : ILaneUnary
    {
        public bool Has128 => HasRound128;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.Floor(x);

        public Vector256<float> Apply(Vector256<float> x) => Vector256.Floor(x);

        public Vector128<float> Apply(Vector128<float> x) => Vector128.Floor(x);
    }

    private readonly struct CeilOp : ILaneUnary
    {
        public bool Has128 => HasRound128;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.Ceiling(x);

        public Vector256<float> Apply(Vector256<float> x) => Vector256.Ceiling(x);

        public Vector128<float> Apply(Vector128<float> x) => Vector128.Ceiling(x);
    }

    /// <summary>Round half to even, like <c>MathF.Round(x, MidpointRounding.ToEven)</c>.</summary>
    private readonly struct RoundOp : ILaneUnary
    {
        public bool Has128 => HasRound128;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.Round(x);

        public Vector256<float> Apply(Vector256<float> x) => Vector256.Round(x);

        public Vector128<float> Apply(Vector128<float> x) => Vector128.Round(x);
    }

    /// <summary>x / (1 + |x|): one rounded add, then a true division.</summary>
    private readonly struct SoftsignOp : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => x / (Vector512<float>.One + Vector512.Abs(x));

        public Vector256<float> Apply(Vector256<float> x) => x / (Vector256<float>.One + Vector256.Abs(x));

        public Vector128<float> Apply(Vector128<float> x) => x / (Vector128<float>.One + Vector128.Abs(x));
    }

    /// <summary>x ≥ 0 ? x : alpha x.</summary>
    private readonly struct LeakyReluOp(float alpha) : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(x, Vector512<float>.Zero), x, x * alpha);

        public Vector256<float> Apply(Vector256<float> x) => Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(x, Vector256<float>.Zero), x, x * alpha);

        public Vector128<float> Apply(Vector128<float> x) => Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(x, Vector128<float>.Zero), x, x * alpha);
    }

    /// <summary>x &gt; alpha ? x : 0.</summary>
    private readonly struct ThresholdedReluOp(float alpha) : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.GreaterThan(x, Vector512.Create(alpha)) & x;

        public Vector256<float> Apply(Vector256<float> x) => Vector256.GreaterThan(x, Vector256.Create(alpha)) & x;

        public Vector128<float> Apply(Vector128<float> x) => Vector128.GreaterThan(x, Vector128.Create(alpha)) & x;
    }

    /// <summary>1 where x is NaN (x ≠ x), else 0.</summary>
    private readonly struct IsNaNOp : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.AndNot(Vector512<float>.One, Vector512.Equals(x, x));

        public Vector256<float> Apply(Vector256<float> x) => Vector256.AndNot(Vector256<float>.One, Vector256.Equals(x, x));

        public Vector128<float> Apply(Vector128<float> x) => Vector128.AndNot(Vector128<float>.One, Vector128.Equals(x, x));
    }

    /// <summary>1 where |x| = ∞, else 0.</summary>
    private readonly struct IsInfOp : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.Equals(Vector512.Abs(x), Vector512.Create(float.PositiveInfinity)) & Vector512<float>.One;

        public Vector256<float> Apply(Vector256<float> x) => Vector256.Equals(Vector256.Abs(x), Vector256.Create(float.PositiveInfinity)) & Vector256<float>.One;

        public Vector128<float> Apply(Vector128<float> x) => Vector128.Equals(Vector128.Abs(x), Vector128.Create(float.PositiveInfinity)) & Vector128<float>.One;
    }

    /// <summary>1 where x = ±0, else 0 (NaN counts as true, so it maps to 0).</summary>
    private readonly struct NotOp : ILaneUnary
    {
        public bool Has128 => true;

        public Vector512<float> Apply(Vector512<float> x) => Vector512.Equals(x, Vector512<float>.Zero) & Vector512<float>.One;

        public Vector256<float> Apply(Vector256<float> x) => Vector256.Equals(x, Vector256<float>.Zero) & Vector256<float>.One;

        public Vector128<float> Apply(Vector128<float> x) => Vector128.Equals(x, Vector128<float>.Zero) & Vector128<float>.One;
    }

    /// <summary>
    /// Elu (<paramref name="inclusive"/>: x ≥ 0 keeps x) and Selu (x &gt; 0 keeps <paramref name="linear"/> x): the negative side is
    /// <paramref name="negative"/> (e^x - 1).
    /// </summary>
    private readonly struct EluOp(float negative, float linear, bool inclusive) : ILaneUnary
    {
        public bool Has128 => true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Apply(Vector512<float> x)
        {
            var keep = inclusive ? Vector512.GreaterThanOrEqual(x, Vector512<float>.Zero) : Vector512.GreaterThan(x, Vector512<float>.Zero);
            var neg = Vector512.Create(negative) * (VectorExp.Exp(x) - Vector512<float>.One);
            return Vector512.ConditionalSelect(keep, inclusive ? x : x * linear, neg);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<float> Apply(Vector256<float> x)
        {
            var keep = inclusive ? Vector256.GreaterThanOrEqual(x, Vector256<float>.Zero) : Vector256.GreaterThan(x, Vector256<float>.Zero);
            var neg = Vector256.Create(negative) * (VectorExp.Exp(x) - Vector256<float>.One);
            return Vector256.ConditionalSelect(keep, inclusive ? x : x * linear, neg);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<float> Apply(Vector128<float> x)
        {
            var keep = inclusive ? Vector128.GreaterThanOrEqual(x, Vector128<float>.Zero) : Vector128.GreaterThan(x, Vector128<float>.Zero);
            var neg = Vector128.Create(negative) * (VectorExp.Exp(x) - Vector128<float>.One);
            return Vector128.ConditionalSelect(keep, inclusive ? x : x * linear, neg);
        }
    }

    private readonly struct CeluOp(float alpha) : ILaneUnary
    {
        public bool Has128 => true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Apply(Vector512<float> x) => Vector512.Max(Vector512<float>.Zero, x)
            + Vector512.Min(Vector512<float>.Zero, Vector512.Create(alpha) * (VectorExp.Exp(x / alpha) - Vector512<float>.One));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<float> Apply(Vector256<float> x) => Vector256.Max(Vector256<float>.Zero, x)
            + Vector256.Min(Vector256<float>.Zero, Vector256.Create(alpha) * (VectorExp.Exp(x / alpha) - Vector256<float>.One));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector128<float> Apply(Vector128<float> x) => Vector128.Max(Vector128<float>.Zero, x)
            + Vector128.Min(Vector128<float>.Zero, Vector128.Create(alpha) * (VectorExp.Exp(x / alpha) - Vector128<float>.One));
    }
}
