using System.Diagnostics.CodeAnalysis;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// The int8 dot product of the Arm64 <see cref="IntGemm"/> tile (#293): <c>sdot</c> by element, signed codes times signed activations.
/// Implemented by structs so the kernel is compiled once per form with every call inlined.
/// </summary>
internal interface IIntGemmSdotOps
{
    /// <summary>
    /// <paramref name="acc"/> plus, per lane j, the sum over 4 bytes of the signed weight codes <paramref name="b"/> (4 per lane) times the
    /// 4 activation values of row <paramref name="row"/> (int32 lane <paramref name="row"/> of <paramref name="a"/>).
    /// </summary>
    public static abstract Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> b, Vector128<sbyte> a, [ConstantExpected(Max = (byte)3)] byte row);

    /// <summary><paramref name="acc"/> + <paramref name="x"/> · <paramref name="s"/> per int32 lane (<c>mla</c>).</summary>
    public static abstract Vector128<int> MultiplyAdd(Vector128<int> acc, Vector128<int> x, Vector128<int> s);
}
