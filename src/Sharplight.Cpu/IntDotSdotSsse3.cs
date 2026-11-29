using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// x86 emulation of <see cref="IntDotSdotNeon"/> (<c>SHARPLIGHT_CPU_INT_DOT_EMULATE_SDOT=1</c> with <c>SHARPLIGHT_CPU_ISA=v128</c>, and the
/// tests), to check the Arm64 fused dots on x86: <c>pmaddubsw</c>(|w|, sign(q, w)) + <c>pmaddwd</c>. Exact: a pair is at most
/// 2 * 128 * 127 &lt; 2^15.
/// </summary>
internal readonly struct IntDotSdotSsse3 : IIntDotSdotOps
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> w, Vector128<sbyte> q)
    {
        var pairs = Ssse3.MultiplyAddAdjacent(Ssse3.Abs(w), Ssse3.Sign(q, w));
        return acc + Sse2.MultiplyAddAdjacent(pairs, Vector128.Create((short)1));
    }
}
