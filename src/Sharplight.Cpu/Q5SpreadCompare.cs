using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

/// <summary>
/// The register form of <see cref="IQ5Spread"/> (the #302 spread, cheaper): each qh half byte-broadcast to 8 lanes (<c>tbl</c>), tested
/// against the lane's bit (<c>cmtst</c>), 16 where clear (<c>bic</c>). Kept to compare with <see cref="Q5SpreadTable"/> in the micro bench.
/// </summary>
internal readonly unsafe struct Q5SpreadCompare : IQ5Spread
{
    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Spread(byte* qh, out Vector128<sbyte> low, out Vector128<sbyte> high)
    {
        var spreadLow = Vector128.Create((byte)0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        var spreadHigh = Vector128.Create((byte)2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        var bitOf = Vector128.Create(0x8040201008040201UL).AsByte();
        var sixteen = Vector128.Create((byte)0x10);
        var h = Vector128.CreateScalarUnsafe(Unsafe.ReadUnaligned<uint>(qh)).AsByte();
        if (AdvSimd.Arm64.IsSupported)
        {
            low = AdvSimd.BitwiseClear(sixteen, AdvSimd.CompareTest(AdvSimd.Arm64.VectorTableLookup(h, spreadLow), bitOf)).AsSByte();
            high = AdvSimd.BitwiseClear(sixteen, AdvSimd.CompareTest(AdvSimd.Arm64.VectorTableLookup(h, spreadHigh), bitOf)).AsSByte();
        }
        else
        {
            low = Vector128.AndNot(sixteen, Vector128.Equals(Vector128.Shuffle(h, spreadLow) & bitOf, bitOf)).AsSByte();
            high = Vector128.AndNot(sixteen, Vector128.Equals(Vector128.Shuffle(h, spreadHigh) & bitOf, bitOf)).AsSByte();
        }
    }
}
