using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Sharplight.Runtime;

namespace Sharplight.Cpu;

/// <summary>
/// The arithmetic of a fake-quantization <c>clip(round(x / s), lo, hi)[ · d]</c> (<see cref="FakeQuantOp"/> and the conv epilogues'
/// <see cref="EpilogueStage"/>s): true f32 division, round half to even, then the clip and the product, each rounded as they are.
/// <para>
/// Reciprocal path (#1928, opt-in with <c>SHARPLIGHT_CPU_FAKE_QUANT_RECIPROCAL=1</c>, see <see cref="DiagnosticSwitches"/>): the vector loops take
/// <c>q = fl(x · r)</c> with <c>r = fl(1 / s)</c> instead of the division, store <c>round(q)</c> clipped wherever every lane of a vector provably
/// rounds like the quotient, and redo the vector with the true division otherwise. Bit-identical to the division in every case. It is off by
/// default because it does not pay on the Zen 5 it was measured on (benchmarks/1928.md): there <c>vdivps</c> is cheaper than the extra
/// round / compare work.
/// </para>
/// <para>
/// Division clip (#1936): the IEEE <see cref="Vector512.Min{T}(Vector512{T}, Vector512{T})"/> / <c>Max</c> lower to <c>vrangeps</c> + 2×
/// <c>vfixupimmps</c> each with AVX-512 (blends with AVX2 / SSE) and cost about as much as the division, so the division loops clip with
/// <c>vminps(hi, vmaxps(lo, k))</c> wherever that is bit-identical, chosen once per call from the bounds (<see cref="ChooseClip"/>,
/// <see cref="FakeQuantNativeClip"/>, <see cref="FakeQuantNativeZeroClip"/>; <c>SHARPLIGHT_CPU_FAKE_QUANT_NATIVE_CLIP=0</c> keeps the IEEE ops).
/// </para>
/// <para>
/// Proof. Let u = 2^-24 (unit roundoff of f32 round-to-nearest), m = 2^-21, t = x / s the exact quotient, f = fl(t) the divided value (what
/// the division path rounds), q = fl(x · r), δ = |q - f|. The path runs only for 2^-100 ≤ |s| ≤ 2^100, so 1/s is a normal number and
/// r = (1/s)(1 + e1) with |e1| ≤ u.
/// <list type="number">
/// <item>|q| ≥ 1/4 (finite): x · r and t are far above the subnormal range, so q = t (1 + e1)(1 + e2) and f = t (1 + e3) (or f = ±∞ when t
/// overflows, which only strengthens the clip argument below) with |e2|, |e3| ≤ u. Hence |t| ≤ |q| / (1 - u)^2 and
/// δ ≤ |t| (3u + u^2) &lt; 3.1 u |q| &lt; |q| · m.</item>
/// <item>|q| &lt; 1/4: then |t| &lt; 1/2 and, with at most 2^-149 of absolute error for subnormal results, δ ≤ 3.1 u |t| + 2^-148 &lt; 2^-20.</item>
/// </list>
/// So δ &lt; 1/2 always and δ &lt; |q| · m for |q| ≥ 1/4. Per call (<see cref="Plan"/>): B_hi ≥ max(lo, hi) + 1 and B_lo ≤ min(lo, hi) - 1 (floats),
/// T_hi ≥ max(B_hi / (1 - m), B_hi / (1 + m)) and T_lo ≤ min(B_lo / (1 - m), B_lo / (1 + m)) rounded outwards, A = max(|T_lo|, |T_hi|) · m and
/// H the largest float ≤ 1/2 - A. A lane is safe when one of these holds (each comparison is false for NaN, so NaN lanes, ±∞ and overflowing
/// products in range are never safe):
/// <list type="bullet">
/// <item><b>above</b>: q &gt; T_hi. Then q - |q| m &gt; B_hi (for q ≥ 0 it is q (1 - m) &gt; T_hi (1 - m) ≥ B_hi, for q &lt; 0 q (1 + m) &gt; B_hi), and
/// q &gt; max(lo, hi) + 1. So f ≥ q - δ &gt; max(lo, hi) + 1/2 and round(f) ≥ f - 1/2 &gt; max(lo, hi), likewise round(q): both exceed both bounds
/// and clip to the same value.</item>
/// <item><b>below</b>: q &lt; T_lo, the mirror image.</item>
/// <item><b>near</b>: |q - round(q)| &lt; H for T_lo ≤ q ≤ T_hi. q - round(q) is exact (for |q| &lt; 2^23 both are multiples of ulp(q) and the
/// difference is at most 1/2; above, q is an integer), and |q| m ≤ A, so |q - round(q)| + |q| m &lt; 1/2: for |q| ≥ 1/4, q is more than
/// |q| m &gt; δ away from every half-integer, so f lies in the same open interval (k - 1/2, k + 1/2) as q and round(f) = round(q) = k, ties
/// included; for |q| &lt; 1/4, round(q) = 0 and |f| ≤ |q| + δ &lt; 1/2, so round(f) = 0.</item>
/// </list>
/// A vector all of whose lanes are safe therefore rounds and clips exactly like the division. Its clip uses <c>vmaxps(k, lo)</c> /
/// <c>vminps(·, hi)</c> instead of the IEEE <see cref="Vector256.Max{T}(Vector256{T}, Vector256{T})"/> sequence: equal for non-NaN k when lo is
/// not -0 and hi not +0 (the only ±0 pairs where the x86 operand rule differs from IEEE max / min), which <see cref="Plan"/> requires. The
/// dequantizing product is the same operation on the same value. Lanes are unsafe only within A of a half-integer (about 2^-13 of the lanes
/// for an int8 range) or for non-finite values; the path is off for |s| outside [2^-100, 2^100], non-finite bounds, lo = -0, hi = +0 and
/// ranges wider than about ±2^19 (H &lt; 1/4).
/// </para>
/// </summary>
internal static unsafe class FakeQuantKernel
{
    /// <summary>Smallest |s| of the reciprocal path (2^-100).</summary>
    internal const float MinScale = 7.88860905e-31f;

    /// <summary>Largest |s| of the reciprocal path (2^100).</summary>
    internal const float MaxScale = 1.2676506e30f;

    private const double Margin = 1.0 / (1 << 21);

    private static readonly bool s_reciprocal = FeatureToggles.ReadBool("SHARPLIGHT_CPU_FAKE_QUANT_RECIPROCAL") is true;

    private static readonly bool s_nativeClip = FeatureToggles.ReadBool("SHARPLIGHT_CPU_FAKE_QUANT_NATIVE_CLIP") is not false;

    /// <summary>
    /// y[i] = clip(round(x[i] / s), lo, hi)[ · d] for <paramref name="n"/> values; <paramref name="y"/> may alias <paramref name="x"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Run(float* x, float* y, long n, float s, float d, bool dequant, float lo, float hi) => Run(x, y, n, s, d, dequant, lo, hi, s_reciprocal, s_nativeClip);

    /// <summary>
    /// <see cref="Run(float*, float*, long, float, float, bool, float, float)"/> with the reciprocal path chosen by <paramref name="reciprocal"/>
    /// and the division loops' x86 clip (#1936, <see cref="ChooseClip"/>) by <paramref name="nativeClip"/> (tests and benchmarks compare both).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(float* x, float* y, long n, float s, float d, bool dequant, float lo, float hi, bool reciprocal, bool nativeClip = true)
    {
        var plan = default(FakeQuantThresholds);
        reciprocal = reciprocal && Plan(s, lo, hi, out plan);

        // Without the dequantizing Mul the vector loops multiply by 1, which changes no value (finite, ±0, ±∞ and quiet NaNs pass
        // unchanged; the rounded quotient is never a signaling NaN).
        float f = dequant ? d : 1f;
        long i = reciprocal
            ? Reciprocal(x, y, n, s, f, lo, hi, plan)
            : (nativeClip ? ChooseClip(lo, hi) : FakeQuantClipKind.Ieee) switch
            {
                FakeQuantClipKind.Native => Divide<FakeQuantNativeClip>(x, y, n, s, f, lo, hi),
                FakeQuantClipKind.NativeZero => Divide<FakeQuantNativeZeroClip>(x, y, n, s, f, lo, hi),
                _ => Divide<FakeQuantIeeeClip>(x, y, n, s, f, lo, hi),
            };

        for (; i < n; i++)
        {
            float q = Math.Min(Math.Max(MathF.Round(x[i] / s, MidpointRounding.ToEven), lo), hi);
            y[i] = dequant ? q * d : q;
        }
    }

    /// <summary>
    /// The clip of the division loops for bounds <paramref name="lo"/>, <paramref name="hi"/> (#1936): the x86 <c>vmaxps</c> / <c>vminps</c>
    /// wherever they give what IEEE max / min give for every k (NaN included) — any non-NaN lo with hi not NaN or -0, lo = +0 with one extra
    /// <c>+ 0</c> — and the IEEE operations otherwise (see <see cref="FakeQuantNativeClip"/>).
    /// </summary>
    internal static FakeQuantClipKind ChooseClip(float lo, float hi)
    {
        if (float.IsNaN(lo) || float.IsNaN(hi) || hi == 0 && float.IsNegative(hi))
        {
            return FakeQuantClipKind.Ieee;
        }

        return lo == 0 && !float.IsNegative(lo) ? FakeQuantClipKind.NativeZero : FakeQuantClipKind.Native;
    }

    /// <summary>The widest vector loops of the reciprocal path from 0; returns the first index they did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Reciprocal(float* x, float* y, long n, float s, float f, float lo, float hi, FakeQuantThresholds plan)
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            i = Reciprocal512(x, y, n, i, s, f, lo, hi, plan);
        }

        if (CpuIsa.Use256)
        {
            i = Reciprocal256(x, y, n, i, s, f, lo, hi, plan);
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            i = Reciprocal128(x, y, n, i, s, f, lo, hi, plan);
        }

        return i;
    }

    /// <summary>The widest vector loops of the division with clip <typeparamref name="TClip"/> from 0; returns the first index they did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static long Divide<TClip>(float* x, float* y, long n, float s, float f, float lo, float hi)
        where TClip : struct, IFakeQuantClip
    {
        long i = 0;
        if (CpuIsa.Use512)
        {
            i = Divide512<TClip>(x, y, n, i, s, f, lo, hi);
        }

        if (CpuIsa.Use256)
        {
            i = Divide256<TClip>(x, y, n, i, s, f, lo, hi);
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            i = Divide128<TClip>(x, y, n, i, s, f, lo, hi);
        }

        return i;
    }

    /// <summary>
    /// The per-call constants of the reciprocal path (H, T_hi, T_lo of the proof above), or false where the path is off: |s| outside
    /// [2^-100, 2^100], NaN / infinite bounds, lo = -0, hi = +0, or H &lt; 1/4.
    /// </summary>
    internal static bool Plan(float s, float lo, float hi, out FakeQuantThresholds plan)
    {
        plan = default;
        float abs = MathF.Abs(s);
        if (!(abs >= MinScale && abs <= MaxScale) || !float.IsFinite(lo) || !float.IsFinite(hi)
            || float.IsNegative(lo) && lo == 0 || !float.IsNegative(hi) && hi == 0)
        {
            return false;
        }

        double bhi = Up((double)Math.Max(lo, hi) + 1);
        double blo = Down((double)Math.Min(lo, hi) - 1);
        float thi = Up(Math.Max(bhi / (1 - Margin), bhi / (1 + Margin)));
        float tlo = Down(Math.Min(blo / (1 - Margin), blo / (1 + Margin)));
        double a = Math.Max(Math.Abs((double)thi), Math.Abs((double)tlo)) * Margin;
        float h = Down(0.5 - a);
        if (!(h >= 0.25f) || !float.IsFinite(thi) || !float.IsFinite(tlo))
        {
            return false;
        }

        plan = new FakeQuantThresholds(h, thi, tlo, 1f / s);
        return true;
    }

    /// <summary>The smallest float ≥ <paramref name="v"/>.</summary>
    private static float Up(double v)
    {
        float b = (float)v;
        return b < v ? MathF.BitIncrement(b) : b;
    }

    /// <summary>The largest float ≤ <paramref name="v"/>.</summary>
    private static float Down(double v)
    {
        float b = (float)v;
        return b > v ? MathF.BitDecrement(b) : b;
    }

    /// <summary>16-lane reciprocal loop from <paramref name="i"/> (see the class remarks); returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Reciprocal512(float* x, float* y, long n, long i, float s, float d, float lo, float hi, FakeQuantThresholds plan)
    {
        var vs = Vector512.Create(s);
        var vd = Vector512.Create(d);
        var vlo = Vector512.Create(lo);
        var vhi = Vector512.Create(hi);
        var vr = Vector512.Create(plan.Reciprocal);
        var vh = Vector512.Create(plan.H);
        var vthi = Vector512.Create(plan.Thi);
        var vtlo = Vector512.Create(plan.Tlo);
        for (; i + 16 <= n; i += 16)
        {
            var vx = Vector512.Load(x + i);
            var q = vx * vr;
            var k = Vector512.Round(q);
            var safe = Vector512.LessThan(Vector512.Abs(q - k), vh) | Vector512.GreaterThan(q, vthi) | Vector512.LessThan(q, vtlo);
            if (Vector512.EqualsAll(safe.AsUInt32(), Vector512<uint>.AllBitsSet))
            {
                (Avx512F.Min(Avx512F.Max(k, vlo), vhi) * vd).Store(y + i);
            }
            else
            {
                (Vector512.Min(Vector512.Max(Vector512.Round(vx / vs), vlo), vhi) * vd).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>16-lane division loop with clip <typeparamref name="TClip"/> from <paramref name="i"/>; returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Divide512<TClip>(float* x, float* y, long n, long i, float s, float d, float lo, float hi)
        where TClip : struct, IFakeQuantClip
    {
        var vs = Vector512.Create(s);
        var vd = Vector512.Create(d);
        var vlo = Vector512.Create(lo);
        var vhi = Vector512.Create(hi);
        for (; i + 16 <= n; i += 16)
        {
            (TClip.Clip(Vector512.Round(Vector512.Load(x + i) / vs), vlo, vhi) * vd).Store(y + i);
        }

        return i;
    }

    /// <summary>8-lane reciprocal loop from <paramref name="i"/> (see the class remarks); returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Reciprocal256(float* x, float* y, long n, long i, float s, float d, float lo, float hi, FakeQuantThresholds plan)
    {
        var vs = Vector256.Create(s);
        var vd = Vector256.Create(d);
        var vlo = Vector256.Create(lo);
        var vhi = Vector256.Create(hi);
        var vr = Vector256.Create(plan.Reciprocal);
        var vh = Vector256.Create(plan.H);
        var vthi = Vector256.Create(plan.Thi);
        var vtlo = Vector256.Create(plan.Tlo);
        for (; i + 8 <= n; i += 8)
        {
            var vx = Vector256.Load(x + i);
            var q = vx * vr;
            var k = Vector256.Round(q);
            var safe = Vector256.LessThan(Vector256.Abs(q - k), vh) | Vector256.GreaterThan(q, vthi) | Vector256.LessThan(q, vtlo);
            if (Vector256.EqualsAll(safe.AsUInt32(), Vector256<uint>.AllBitsSet))
            {
                (Avx.Min(Avx.Max(k, vlo), vhi) * vd).Store(y + i);
            }
            else
            {
                (Vector256.Min(Vector256.Max(Vector256.Round(vx / vs), vlo), vhi) * vd).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>8-lane division loop with clip <typeparamref name="TClip"/> from <paramref name="i"/>; returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Divide256<TClip>(float* x, float* y, long n, long i, float s, float d, float lo, float hi)
        where TClip : struct, IFakeQuantClip
    {
        var vs = Vector256.Create(s);
        var vd = Vector256.Create(d);
        var vlo = Vector256.Create(lo);
        var vhi = Vector256.Create(hi);
        for (; i + 8 <= n; i += 8)
        {
            (TClip.Clip(Vector256.Round(Vector256.Load(x + i) / vs), vlo, vhi) * vd).Store(y + i);
        }

        return i;
    }

    /// <summary>4-lane reciprocal loop from <paramref name="i"/> (see the class remarks); returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Reciprocal128(float* x, float* y, long n, long i, float s, float d, float lo, float hi, FakeQuantThresholds plan)
    {
        var vs = Vector128.Create(s);
        var vd = Vector128.Create(d);
        var vlo = Vector128.Create(lo);
        var vhi = Vector128.Create(hi);
        var vr = Vector128.Create(plan.Reciprocal);
        var vh = Vector128.Create(plan.H);
        var vthi = Vector128.Create(plan.Thi);
        var vtlo = Vector128.Create(plan.Tlo);
        for (; i + 4 <= n; i += 4)
        {
            var vx = Vector128.Load(x + i);
            var q = vx * vr;
            var k = Vector128.Round(q);
            var safe = Vector128.LessThan(Vector128.Abs(q - k), vh) | Vector128.GreaterThan(q, vthi) | Vector128.LessThan(q, vtlo);
            if (Vector128.EqualsAll(safe.AsUInt32(), Vector128<uint>.AllBitsSet))
            {
                (NativeClip128(k, vlo, vhi) * vd).Store(y + i);
            }
            else
            {
                (Vector128.Min(Vector128.Max(Vector128.Round(vx / vs), vlo), vhi) * vd).Store(y + i);
            }
        }

        return i;
    }

    /// <summary>4-lane division loop with clip <typeparamref name="TClip"/> from <paramref name="i"/>; returns the first index it did not do.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long Divide128<TClip>(float* x, float* y, long n, long i, float s, float d, float lo, float hi)
        where TClip : struct, IFakeQuantClip
    {
        var vs = Vector128.Create(s);
        var vd = Vector128.Create(d);
        var vlo = Vector128.Create(lo);
        var vhi = Vector128.Create(hi);
        for (; i + 4 <= n; i += 4)
        {
            (TClip.Clip(Vector128.Round(Vector128.Load(x + i) / vs), vlo, vhi) * vd).Store(y + i);
        }

        return i;
    }

    /// <summary>
    /// clip(k, lo, hi) of a NaN-free k: <c>maxps(k, lo)</c> / <c>minps(·, hi)</c> on x86 (equal to IEEE max / min under <see cref="Plan"/>'s
    /// bounds), the IEEE operations elsewhere (Arm's <c>fmax</c> / <c>fmin</c> are single instructions).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> NativeClip128(Vector128<float> k, Vector128<float> lo, Vector128<float> hi)
        => Sse.IsSupported ? Sse.Min(Sse.Max(k, lo), hi) : Vector128.Min(Vector128.Max(k, lo), hi);
}
