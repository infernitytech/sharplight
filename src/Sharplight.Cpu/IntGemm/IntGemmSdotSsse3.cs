using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

/// <summary>
/// x86 emulation of <see cref="IntGemmSdotNeon"/> (<c>SHARPLIGHT_CPU_INT_GEMM_EMULATE_SDOT=1</c>), to check the Arm64 tile's packing and
/// kernel on x86: row broadcast (<c>pshufd</c>), then <c>pmaddubsw</c>(|b|, sign(a, b)) + <c>pmaddwd</c>. Exact for codes in [-128, 127]
/// and activations in [-127, 127]: a pair is at most 2 · 128 · 127 &lt; 2^15.
/// </summary>
internal readonly struct IntGemmSdotSsse3 : IIntGemmSdotOps
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> b, Vector128<sbyte> a, [ConstantExpected(Max = (byte)3)] byte row)
    {
        var x = Vector128.Create(a.AsInt32().GetElement(row)).AsSByte();
        var pairs = Ssse3.MultiplyAddAdjacent(Ssse3.Abs(b), Ssse3.Sign(x, b));
        return acc + Sse2.MultiplyAddAdjacent(pairs, Vector128.Create((short)1));
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> MultiplyAdd(Vector128<int> acc, Vector128<int> x, Vector128<int> s)
    {
        return acc + x * s;
    }
}
