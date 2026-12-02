using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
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
    /// a * b + c of one value, fused or not by the same rule as the vector form: a fused instruction with FMA3 / NEON, else a separate
    /// multiply and add (never the C library's <c>fmaf</c>, which an SSE-only NativeAOT build would call for <see cref="MathF.FusedMultiplyAdd"/>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ScalarMultiplyAdd(float a, float b, float c) => Fma.IsSupported || AdvSimd.IsSupported ? MathF.FusedMultiplyAdd(a, b, c) : (a * b) + c;
}
