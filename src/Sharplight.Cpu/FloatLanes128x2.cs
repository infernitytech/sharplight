using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Eight float lanes as a pair of 128-bit vectors (Arm64 NEON and the x86 v128 tier): the lane count of the AVX2 tier, so every
/// broadcast feeds two multiply-adds and the tiled kernels keep their task shapes. <see cref="Fma"/> is fused with NEON or FMA3,
/// else a multiply and an add (<see cref="Vec128.MultiplyAdd"/>).
/// </summary>
internal readonly unsafe struct FloatLanes128x2(Vector128<float> lower, Vector128<float> upper) : IFloatLanes<FloatLanes128x2>
{
    private readonly Vector128<float> _lower = lower;
    private readonly Vector128<float> _upper = upper;

    public static int Count => 8;

    public static FloatLanes128x2 Zero => new(Vector128<float>.Zero, Vector128<float>.Zero);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Broadcast(float value)
    {
        var v = Vector128.Create(value);
        return new(v, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Load(float* p) => new(Vector128.Load(p), Vector128.Load(p + 4));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(FloatLanes128x2 v, float* p)
    {
        v._lower.Store(p);
        v._upper.Store(p + 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Fma(FloatLanes128x2 a, FloatLanes128x2 b, FloatLanes128x2 c) =>
        new(Vec128.MultiplyAdd(a._lower, b._lower, c._lower), Vec128.MultiplyAdd(a._upper, b._upper, c._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 FmaBroadcast(FloatLanes128x2 a, float* b, FloatLanes128x2 c)
    {
        var v = Vector128.Create(*b);
        return new(Vec128.MultiplyAdd(a._lower, v, c._lower), Vec128.MultiplyAdd(a._upper, v, c._upper));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Multiply(FloatLanes128x2 a, FloatLanes128x2 b) => new(a._lower * b._lower, a._upper * b._upper);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Add(FloatLanes128x2 a, FloatLanes128x2 b) => new(a._lower + b._lower, a._upper + b._upper);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Subtract(FloatLanes128x2 a, FloatLanes128x2 b) => new(a._lower - b._lower, a._upper - b._upper);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Max(FloatLanes128x2 a, FloatLanes128x2 b) =>
        new(Vector128.Max(a._lower, b._lower), Vector128.Max(a._upper, b._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 MaxNative(FloatLanes128x2 a, FloatLanes128x2 b) =>
        new(Vector128.MaxNative(a._lower, b._lower), Vector128.MaxNative(a._upper, b._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Min(FloatLanes128x2 a, FloatLanes128x2 b) =>
        new(Vector128.Min(a._lower, b._lower), Vector128.Min(a._upper, b._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Clip<TClip>(FloatLanes128x2 v, FloatLanes128x2 lo, FloatLanes128x2 hi)
        where TClip : struct, IVectorClip =>
        new(TClip.Clip(v._lower, lo._lower, hi._lower), TClip.Clip(v._upper, lo._upper, hi._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 Exp(FloatLanes128x2 x) => new(VectorExp.Exp(x._lower), VectorExp.Exp(x._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 ExpNonPositive(FloatLanes128x2 x) => new(VectorExp.ExpNonPositive(x._lower), VectorExp.ExpNonPositive(x._upper));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 ZeroIfNegativeInfinity(FloatLanes128x2 v)
    {
        var negativeInfinity = Vector128.Create(float.NegativeInfinity);
        return new(
            Vector128.ConditionalSelect(Vector128.Equals(v._lower, negativeInfinity), Vector128<float>.Zero, v._lower),
            Vector128.ConditionalSelect(Vector128.Equals(v._upper, negativeInfinity), Vector128<float>.Zero, v._upper));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static FloatLanes128x2 KeepInRange(FloatLanes128x2 v, int j, int* first, int* end)
    {
        var jv = Vector128.Create(j);
        var negativeInfinity = Vector128.Create(float.NegativeInfinity);
        var lower = Vector128.GreaterThanOrEqual(jv, Vector128.Load(first)) & Vector128.LessThan(jv, Vector128.Load(end));
        var upper = Vector128.GreaterThanOrEqual(jv, Vector128.Load(first + 4)) & Vector128.LessThan(jv, Vector128.Load(end + 4));
        return new(
            Vector128.ConditionalSelect(lower.AsSingle(), v._lower, negativeInfinity),
            Vector128.ConditionalSelect(upper.AsSingle(), v._upper, negativeInfinity));
    }
}
