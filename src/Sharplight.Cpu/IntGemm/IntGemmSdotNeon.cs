using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

/// <summary>Arm64 <see cref="IntGemm"/> dot product: <c>sdot vd.4s, vn.16b, vm.4b[row]</c> (<see cref="Dp.DotProductBySelectedQuadruplet(Vector128{int}, Vector128{sbyte}, Vector128{sbyte}, byte)"/>).</summary>
internal readonly struct IntGemmSdotNeon : IIntGemmSdotOps
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> b, Vector128<sbyte> a, [ConstantExpected(Max = (byte)3)] byte row)
    {
        return Dp.DotProductBySelectedQuadruplet(acc, b, a, row);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> MultiplyAdd(Vector128<int> acc, Vector128<int> x, Vector128<int> s)
    {
        return AdvSimd.MultiplyAdd(acc, x, s);
    }
}
