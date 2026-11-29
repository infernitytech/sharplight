using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

/// <summary>
/// The <c>neon</c> form of <see cref="IIntDotSdotOps"/> (no FEAT_DotProd): <c>smull</c> / <c>smull2</c> to int16 (a product is at most
/// 128 * 127), <c>saddlp</c> to int32 pairs and one <c>addp</c> to the sums of four, the same lanes as <c>sdot</c>.
/// </summary>
internal readonly struct IntDotSdotWidenNeon : IIntDotSdotOps
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Dot(Vector128<int> acc, Vector128<sbyte> w, Vector128<sbyte> q)
    {
        var lo = AdvSimd.AddPairwiseWidening(AdvSimd.MultiplyWideningLower(w.GetLower(), q.GetLower()));
        var hi = AdvSimd.AddPairwiseWidening(AdvSimd.MultiplyWideningUpper(w, q));
        return acc + AdvSimd.Arm64.AddPairwise(lo, hi);
    }
}
