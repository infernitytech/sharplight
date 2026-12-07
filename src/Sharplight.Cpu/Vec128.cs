using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>Portable 128-bit helpers of the v128 and NEON kernels.</summary>
internal static class Vec128
{
    /// <summary>
    /// a * b + c: one fused instruction with x86 FMA3 or Arm64 NEON, else a separate multiply and add (an SSE-only x86 host;
    /// <see cref="Vector128.FusedMultiplyAdd(Vector128{float}, Vector128{float}, Vector128{float})"/> would fall back to a per-lane
    /// software fma there, which is far slower than the unfused pair).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> MultiplyAdd(Vector128<float> a, Vector128<float> b, Vector128<float> c)
    {
        if (Fma.IsSupported)
        {
            return Fma.MultiplyAdd(a, b, c);
        }

        if (AdvSimd.IsSupported)
        {
            return AdvSimd.FusedMultiplyAdd(c, a, b);
        }

        return (a * b) + c;
    }

    /// <summary>
    /// a * b + c rounded once (bit for bit <see cref="Vector128.FusedMultiplyAdd(Vector128{float}, Vector128{float}, Vector128{float})"/>),
    /// for kernels whose bits must match the FMA hosts'. With x86 FMA3 / Arm64 NEON one instruction. WebAssembly SIMD128 has no
    /// deterministic fma, and Mono's AOT compiler turns the generic call into four calls of the C library's <c>fmaf</c> (38 % of a Q8_0
    /// decode step, #2124), so there the lanes go through <see cref="FusedMultiplyAddViaDouble"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<float> FusedMultiplyAdd(Vector128<float> a, Vector128<float> b, Vector128<float> c)
    {
        if (Fma.IsSupported || AdvSimd.IsSupported || !PackedSimd.IsSupported)
        {
            return Vector128.FusedMultiplyAdd(a, b, c);
        }

        return FusedMultiplyAddViaDouble(a, b, c);
    }

    /// <summary>
    /// The correctly rounded a * b + c of float lanes in double arithmetic (musl's <c>fmaf</c>, vectorized): the double product of two
    /// floats is exact, the double sum is rounded once, and rounding that to float is the correctly rounded result unless the double
    /// lies exactly halfway between two floats (low 29 mantissa bits 0x10000000) or in the float subnormal range, where its first
    /// rounding may have decided the second; vectors with such a lane take <see cref="MathF.FusedMultiplyAdd"/> per lane.
    /// <see cref="PackedSimd"/> on WebAssembly, generic <see cref="Vector128"/> operations elsewhere (the tests).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> FusedMultiplyAddViaDouble(Vector128<float> a, Vector128<float> b, Vector128<float> c)
    {
        Vector128<double> lo;
        Vector128<double> hi;
        bool rare;
        if (PackedSimd.IsSupported)
        {
            lo = PackedSimd.Add(PackedSimd.Multiply(PackedSimd.ConvertToDoubleLower(a), PackedSimd.ConvertToDoubleLower(b)),
                PackedSimd.ConvertToDoubleLower(c));
            hi = PackedSimd.Add(PackedSimd.Multiply(PackedSimd.ConvertToDoubleLower(UpperPair(a)), PackedSimd.ConvertToDoubleLower(UpperPair(b))),
                PackedSimd.ConvertToDoubleLower(UpperPair(c)));
            // Lane extracts, not PackedSimd.AnyTrue: the interpreter's jiterpreter (non-AOT builds) fails to compile traces with
            // v128.any_true (".NET 11: v128.store expected type v128, found v128.any_true") and runs the whole kernel interpreted.
            var flags = PackedSimd.Or(NeedsSecondLook(lo), NeedsSecondLook(hi));
            rare = (PackedSimd.ExtractScalar(flags, 0) | PackedSimd.ExtractScalar(flags, 1)) != 0;
        }
        else
        {
            lo = (Vector128.WidenLower(a) * Vector128.WidenLower(b)) + Vector128.WidenLower(c);
            hi = (Vector128.WidenUpper(a) * Vector128.WidenUpper(b)) + Vector128.WidenUpper(c);
            rare = (NeedsSecondLook(lo) | NeedsSecondLook(hi)) != Vector128<long>.Zero;
        }

        if (rare)
        {
            return Vector128.Create(MathF.FusedMultiplyAdd(a[0], b[0], c[0]), MathF.FusedMultiplyAdd(a[1], b[1], c[1]),
                MathF.FusedMultiplyAdd(a[2], b[2], c[2]), MathF.FusedMultiplyAdd(a[3], b[3], c[3]));
        }

        if (PackedSimd.IsSupported)
        {
            // f32x4.demote_f64x2_zero gives [x0, x1, 0, 0]; the high pair moves into lanes 2 and 3 (swizzle indices >= 16 give 0).
            var high = PackedSimd.Swizzle(PackedSimd.ConvertToSingle(hi).AsByte(),
                Vector128.Create((byte)16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7));
            return PackedSimd.Or(PackedSimd.ConvertToSingle(lo).AsByte(), high).AsSingle();
        }

        return Vector128.Narrow(lo, hi);
    }

    /// <summary>Lanes 2 and 3 of <paramref name="v"/> moved to lanes 0 and 1 (WebAssembly).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> UpperPair(Vector128<float> v) =>
        PackedSimd.Swizzle(v.AsByte(), Vector128.Create((byte)8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15)).AsSingle();

    /// <summary>All-ones lanes where rounding the double <paramref name="r"/> to float may be off: a float halfway pattern or a nonzero value below 2^-126.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<long> NeedsSecondLook(Vector128<double> r)
    {
        var halfwayMask = Vector128.Create(0x1FFFFFFFL);
        var halfway = Vector128.Create(0x10000000L);
        var smallestNormal = Vector128.Create(1.1754943508222875e-38);
        if (PackedSimd.IsSupported)
        {
            var atHalf = PackedSimd.CompareEqual(PackedSimd.And(r.AsInt64(), halfwayMask), halfway);
            var tiny = PackedSimd.And(PackedSimd.CompareLessThan(PackedSimd.Abs(r), smallestNormal),
                PackedSimd.Not(PackedSimd.CompareEqual(r, Vector128<double>.Zero))).AsInt64();
            return PackedSimd.Or(atHalf, tiny);
        }

        var atHalfGeneric = Vector128.Equals(r.AsInt64() & halfwayMask, halfway);
        var tinyGeneric = (Vector128.LessThan(Vector128.Abs(r), smallestNormal) & ~Vector128.Equals(r, Vector128<double>.Zero)).AsInt64();
        return atHalfGeneric | tinyGeneric;
    }

    /// <summary>
    /// a * b + c of one value, fused or not by the same rule as the vector form: a fused instruction with FMA3 / NEON, else a separate
    /// multiply and add (never the C library's <c>fmaf</c>, which an SSE-only NativeAOT build would call for <see cref="MathF.FusedMultiplyAdd"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ScalarMultiplyAdd(float a, float b, float c) => Fma.IsSupported || AdvSimd.IsSupported ? MathF.FusedMultiplyAdd(a, b, c) : (a * b) + c;
}
