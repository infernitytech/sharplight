using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// The <see cref="IIntDotSdotOps"/> form of the generic 128-bit tier without SSSE3 or NEON (#2124): WebAssembly SIMD128 and x86 SSE2-only
/// hosts. The even and odd bytes of each 16-bit lane are sign-extended in place by shifts (no shuffles), and one 16-bit multiply with
/// pairwise int32 add per half (WebAssembly <c>i32x4.dot_i16x8_s</c> = <see cref="PackedSimd.Dot"/>, SSE2 <c>pmaddwd</c>) gives
/// [b0 + b2, b4 + b6, ...] and [b1 + b3, b5 + b7, ...], whose sum is exactly <c>sdot</c>'s lanes of four. Exact: the products are int16
/// (at most 128 * 127), the sums int32.
/// </summary>
internal readonly struct IntDotSdotV128 : IIntDotSdotOps
{
    /// <summary>Whether this host has the pairwise 16-bit dot (<c>i32x4.dot_i16x8_s</c> or <c>pmaddwd</c>) the form is built on.</summary>
    public static bool IsSupported => Vector128.IsHardwareAccelerated && (PackedSimd.IsSupported || Sse2.IsSupported);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> w, Vector128<sbyte> q)
    {
        var w16 = w.AsInt16();
        var q16 = q.AsInt16();
        return acc + PairDot(EvenBytes(w16), EvenBytes(q16)) + PairDot(OddBytes(w16), OddBytes(q16));
    }

    /// <summary>
    /// The low (even) byte of each 16-bit lane sign-extended. Explicit <see cref="PackedSimd"/> shifts on WebAssembly: Mono's AOT compiler
    /// leaves the generic <see cref="Vector128.ShiftLeft(Vector128{short}, int)"/> / <c>ShiftRightArithmetic</c> of int16 as calls into
    /// their software fallbacks (56 % of a decode step, #2124).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<short> EvenBytes(Vector128<short> v) => PackedSimd.IsSupported
        ? PackedSimd.ShiftRightArithmetic(PackedSimd.ShiftLeft(v, 8), 8)
        : Vector128.ShiftRightArithmetic(Vector128.ShiftLeft(v, 8), 8);

    /// <summary>The high (odd) byte of each 16-bit lane sign-extended.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<short> OddBytes(Vector128<short> v) => PackedSimd.IsSupported
        ? PackedSimd.ShiftRightArithmetic(v, 8)
        : Vector128.ShiftRightArithmetic(v, 8);

    /// <summary>The high (odd) byte of each 16-bit lane zero-extended.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<short> OddBytesUnsigned(Vector128<short> v) => PackedSimd.IsSupported
        ? PackedSimd.ShiftRightLogical(v, 8)
        : Vector128.ShiftRightLogical(v, 8);

    /// <summary>
    /// Per int32 lane j, <c>a[2j] * b[2j] + a[2j + 1] * b[2j + 1]</c> in int32 (<c>i32x4.dot_i16x8_s</c> / <c>pmaddwd</c>; elsewhere
    /// a 16-bit multiply and shifts, exact while a product fits int16).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<int> PairDot(Vector128<short> a, Vector128<short> b)
    {
        if (PackedSimd.IsSupported)
        {
            return PackedSimd.Dot(a, b);
        }

        if (Sse2.IsSupported)
        {
            return Sse2.MultiplyAddAdjacent(a, b);
        }

        return PairDotPortable(a, b);
    }

    /// <summary>The portable form of <see cref="PairDot"/>: a 16-bit multiply, the pairs' halves sign-extended by shifts and added.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<int> PairDotPortable(Vector128<short> a, Vector128<short> b)
    {
        var p = (a * b).AsInt32();
        return Vector128.ShiftRightArithmetic(Vector128.ShiftLeft(p, 16), 16) + Vector128.ShiftRightArithmetic(p, 16);
    }
}
