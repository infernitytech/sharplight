using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

/// <summary>The <c>neondot</c> form of <see cref="IIntDotSdotOps"/>: <c>sdot vd.4s, vn.16b, vm.16b</c>.</summary>
internal readonly struct IntDotSdotNeon : IIntDotSdotOps
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> w, Vector128<sbyte> q) => Dp.DotProduct(acc, w, q);
}
