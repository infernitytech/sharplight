using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Sharplight.Cpu;

/// <summary>
/// Q5_1 { f16 d; f16 m; u32 qh; u8 qs[16] } for the Arm64 fused dot: the codes minus 16 as Q5_0 has them (nibble minus the
/// fifth-bit spread <typeparamref name="TSpread"/>'s offset), so the value d * q + m is d * (q - 16) + (m + 16 d). Every spread gives the
/// same bits; <c>IntDot</c> picks the one of Q5_0 per sdot form (#348).
/// </summary>
/// <typeparam name="TSpread">The fifth-bit spread (<see cref="Q5SpreadTable"/> or <see cref="Q5SpreadCompare"/>).</typeparam>
internal readonly unsafe struct Q5_1SdotBlock<TSpread> : ISdotBlock32
    where TSpread : struct, IQ5Spread
{
    /// <inheritdoc/>
    public static int Bytes => 24;

    /// <inheritdoc/>
    public static bool HasMin => true;

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector128<int> Lanes<TOps>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb)
        where TOps : struct, IIntDotSdotOps
    {
        TSpread.Spread(p + 4, out var offLow, out var offHigh);
        var bits = Vector128.Load(p + 8);
        var w0 = (bits & Vector128.Create((byte)0x0F)).AsSByte() - offLow;
        var w1 = Vector128.ShiftRightLogical(bits, 4).AsSByte() - offHigh;
        return TOps.Dot(TOps.Dot(Vector128<int>.Zero, w0, qa), w1, qb);
    }

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Scale(byte* p) => Quant.H(p);

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Min(byte* p) => MathF.FusedMultiplyAdd(16f, Quant.H(p), Quant.H(p + 2));
}
