using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Sharplight.Cpu;

// The Arm64 fused integer dots of the formats #302 left on Decode + Dot (#328): Q4_1 / Q5_1 / IQ4_NL through the generic 32-value block
// driver (ISdotBlock32; Q4_1 / Q5_1 mins from the activation row's group sums), Q5_K as Q4_K with qh's fifth bit, IQ4_XS's codebook by a
// tbl lookup with its 6-bit sub-block scales in int32. Same structure as IntDot.FusedNeon.cs: one float conversion per 32 values.
internal static unsafe partial class IntDot
{
    /// <summary>The IQ4_NL / IQ4_XS codebook (ggml's <c>kvalues_iq4nl</c>) as signed bytes.</summary>
    internal static Vector128<sbyte> Iq4Codebook
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector128.Create((sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
    }

    /// <summary>Bytes of <paramref name="table"/> at <paramref name="index"/> (every index below 16): <c>tbl</c> on Arm64, <c>pshufb</c> on x86.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<sbyte> Lookup16(Vector128<sbyte> table, Vector128<byte> index)
    {
        if (AdvSimd.Arm64.IsSupported)
        {
            return AdvSimd.Arm64.VectorTableLookup(table.AsByte(), index).AsSByte();
        }

        if (Ssse3.IsSupported)
        {
            return Ssse3.Shuffle(table, index.AsSByte());
        }

        return Vector128.Shuffle(table, index.AsSByte());
    }

    /// <summary>
    /// A row of 32-value <typeparamref name="TBlock"/> blocks: per block the sdot lanes converted once and scaled by the activation scale
    /// times the block scale (two blocks per iteration on their own accumulators), the mins term min * sum(x) in float per block.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotBlocks32Sdot<TOps, TBlock>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
        where TBlock : struct, ISdotBlock32
    {
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        float mins0 = 0f;
        float mins1 = 0f;
        int bytes = TBlock.Bytes;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p += 2 * bytes)
        {
            sbyte* q = x.Q + BlockSize * blk;
            acc0 = Block32Sdot<TOps, TBlock>(p, Vector128.Load(q), Vector128.Load(q + 16), BlockScale(x, blk), acc0);
            acc1 = Block32Sdot<TOps, TBlock>(p + bytes, Vector128.Load(q + 32), Vector128.Load(q + 48), BlockScale(x, blk + 1), acc1);
            if (TBlock.HasMin)
            {
                mins0 = Block32Min<TBlock>(p, x, blk, mins0);
                mins1 = Block32Min<TBlock>(p + bytes, x, blk + 1, mins1);
            }
        }

        if (blk < blocks)
        {
            sbyte* q = x.Q + BlockSize * blk;
            acc0 = Block32Sdot<TOps, TBlock>(p, Vector128.Load(q), Vector128.Load(q + 16), BlockScale(x, blk), acc0);
            if (TBlock.HasMin)
            {
                mins0 = Block32Min<TBlock>(p, x, blk, mins0);
            }
        }

        float r = Vector128.Sum(acc0 + acc1);
        return TBlock.HasMin ? r + (mins0 + mins1) : r;
    }

    /// <summary>Two rows of <see cref="DotBlocks32Sdot{TOps, TBlock}"/> in one pass: the activation codes and scales loaded once per block pair, each row's arithmetic as alone.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotBlocks32Sdotx2<TOps, TBlock>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
        where TBlock : struct, ISdotBlock32
    {
        var acc00 = Vector128<float>.Zero;
        var acc01 = Vector128<float>.Zero;
        var acc10 = Vector128<float>.Zero;
        var acc11 = Vector128<float>.Zero;
        float mins00 = 0f;
        float mins01 = 0f;
        float mins10 = 0f;
        float mins11 = 0f;
        int bytes = TBlock.Bytes;
        int blocks = k / BlockSize;
        int blk = 0;
        for (; blk + 2 <= blocks; blk += 2, p0 += 2 * bytes, p1 += 2 * bytes)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var qc = Vector128.Load(q + 32);
            var qd = Vector128.Load(q + 48);
            var s0 = BlockScale(x, blk);
            var s1 = BlockScale(x, blk + 1);
            acc00 = Block32Sdot<TOps, TBlock>(p0, qa, qb, s0, acc00);
            acc10 = Block32Sdot<TOps, TBlock>(p1, qa, qb, s0, acc10);
            acc01 = Block32Sdot<TOps, TBlock>(p0 + bytes, qc, qd, s1, acc01);
            acc11 = Block32Sdot<TOps, TBlock>(p1 + bytes, qc, qd, s1, acc11);
            if (TBlock.HasMin)
            {
                mins00 = Block32Min<TBlock>(p0, x, blk, mins00);
                mins10 = Block32Min<TBlock>(p1, x, blk, mins10);
                mins01 = Block32Min<TBlock>(p0 + bytes, x, blk + 1, mins01);
                mins11 = Block32Min<TBlock>(p1 + bytes, x, blk + 1, mins11);
            }
        }

        if (blk < blocks)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var s0 = BlockScale(x, blk);
            acc00 = Block32Sdot<TOps, TBlock>(p0, qa, qb, s0, acc00);
            acc10 = Block32Sdot<TOps, TBlock>(p1, qa, qb, s0, acc10);
            if (TBlock.HasMin)
            {
                mins00 = Block32Min<TBlock>(p0, x, blk, mins00);
                mins10 = Block32Min<TBlock>(p1, x, blk, mins10);
            }
        }

        r0 = Vector128.Sum(acc00 + acc01);
        r1 = Vector128.Sum(acc10 + acc11);
        if (TBlock.HasMin)
        {
            r0 += mins00 + mins01;
            r1 += mins10 + mins11;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Block32Sdot<TOps, TBlock>(byte* p, Vector128<sbyte> qa, Vector128<sbyte> qb, Vector128<float> xs, Vector128<float> acc)
        where TOps : struct, IIntDotSdotOps
        where TBlock : struct, ISdotBlock32 =>
        Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(TBlock.Lanes<TOps>(p, qa, qb)), xs * TBlock.Scale(p), acc);

    /// <summary><paramref name="mins"/> plus block <paramref name="blk"/>'s min times its activation sum (the two group sums).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Block32Min<TBlock>(byte* p, Q8Row x, int blk, float mins)
        where TBlock : struct, ISdotBlock32
    {
        float* gs = x.GroupSums + 2 * blk;
        return MathF.FusedMultiplyAdd(TBlock.Min(p), gs[0] + gs[1], mins);
    }

    /// <summary>
    /// Q5_1 on the sdot form <typeparamref name="TOps"/>: Q5_0's per-form fifth-bit spread (<see cref="UsesQ5SpreadCompare{TOps}"/>; on
    /// <c>neondot</c> the register form is 1.06-1.08x the table on the M1 in every run and 0.90-1.04x on the N2; #348, benchmarks §184.2).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotQ5_1Sdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps => UsesQ5SpreadCompare<TOps>()
            ? DotQ5_1Sdot<TOps, Q5SpreadCompare>(p, x, k)
            : DotQ5_1Sdot<TOps, Q5SpreadTable>(p, x, k);

    /// <summary><see cref="DotQ5_1Sdot{TOps}"/> with the fifth-bit spread <typeparamref name="TSpread"/> (every spread gives the same bits).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float DotQ5_1Sdot<TOps, TSpread>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
        where TSpread : struct, IQ5Spread => DotBlocks32Sdot<TOps, Q5_1SdotBlock<TSpread>>(p, x, k);

    /// <summary>Two rows of <see cref="DotQ5_1Sdot{TOps}"/> in one pass (the same spread as one row).</summary>
    private static void DotQ5_1Sdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        if (UsesQ5SpreadCompare<TOps>())
        {
            DotBlocks32Sdotx2<TOps, Q5_1SdotBlock<Q5SpreadCompare>>(p0, p1, x, k, out r0, out r1);
        }
        else
        {
            DotBlocks32Sdotx2<TOps, Q5_1SdotBlock<Q5SpreadTable>>(p0, p1, x, k, out r0, out r1);
        }
    }

    /// <summary>
    /// Q5_K { f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] } per 256 values: Q4_K's arithmetic (<see cref="DotQ4KSdot{TOps}"/>)
    /// on the 5-bit codes 0..31 (nibble | qh bit &lt;&lt; 4; sub-block 2j takes bit 2j, 2j + 1 bit 2j + 1).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ5KSdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var total = Vector128<float>.Zero;
        var mins = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            Q5KBlockSdot<TOps>(p + blk * 176, x, blk, ref total, ref mins);
        }

        return Vector128.Sum(total - mins);
    }

    /// <summary>Two rows of <see cref="DotQ5KSdot{TOps}"/> in one pass (each row's arithmetic as alone).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ5KSdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var total0 = Vector128<float>.Zero;
        var mins0 = Vector128<float>.Zero;
        var total1 = Vector128<float>.Zero;
        var mins1 = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            Q5KBlockSdot<TOps>(p0 + blk * 176, x, blk, ref total0, ref mins0);
            Q5KBlockSdot<TOps>(p1 + blk * 176, x, blk, ref total1, ref mins1);
        }

        r0 = Vector128.Sum(total0 - mins0);
        r1 = Vector128.Sum(total1 - mins1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q5KBlockSdot<TOps>(byte* p, Q8Row x, int blk, ref Vector128<float> total, ref Vector128<float> mins)
        where TOps : struct, IIntDotSdotOps
    {
        var mask = Vector128.Create((byte)0x0F);
        var five = Vector128.Create((byte)0x10);
        sbyte* q = x.Q + blk * 256;
        float* laneScales = x.LaneScales + blk * 64;
        float d = Quant.H(p);
        KMinsSdot(p, x.GroupSums + blk * 16, ref mins, out ulong scaleBytes);

        // qh bit 2j of byte i is the fifth bit of sub-block 2j's value i (bytes 0..15 values 0..15, 16..31 values 16..31), bit 2j + 1
        // sub-block 2j + 1's; shifted right by two per sub-block pair, bit 0 / bit 1 move to bit 4 by << 4 / << 3.
        var h0 = Vector128.Load(p + 16);
        var h1 = Vector128.Load(p + 32);
        byte* qs = p + 48;
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        for (int j = 0; j < 4; j++, qs += 32, q += 64, laneScales += 16, scaleBytes >>= 16)
        {
            var b0 = Vector128.Load(qs);
            var b1 = Vector128.Load(qs + 16);
            var w00 = ((b0 & mask) | (Vector128.ShiftLeft(h0, 4) & five)).AsSByte();
            var w01 = ((b1 & mask) | (Vector128.ShiftLeft(h1, 4) & five)).AsSByte();
            var w10 = (Vector128.ShiftRightLogical(b0, 4) | (Vector128.ShiftLeft(h0, 3) & five)).AsSByte();
            var w11 = (Vector128.ShiftRightLogical(b1, 4) | (Vector128.ShiftLeft(h1, 3) & five)).AsSByte();
            var lanes0 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, w00, Vector128.Load(q)), w01, Vector128.Load(q + 16));
            var lanes1 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, w10, Vector128.Load(q + 32)), w11, Vector128.Load(q + 48));
            int sc0 = (int)(scaleBytes & 0xFF);
            int sc1 = (int)((scaleBytes >> 8) & 0xFF);
            acc0 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes0 * sc0), Vector128.Load(laneScales), acc0);
            acc1 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes1 * sc1), Vector128.Load(laneScales + 8), acc1);
            h0 = Vector128.ShiftRightLogical(h0, 2);
            h1 = Vector128.ShiftRightLogical(h1, 2);
        }

        total = Vec128.FusedMultiplyAdd(acc0 + acc1, Vector128.Create(d), total);
    }

    /// <summary>
    /// IQ4_XS { f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } per 256 values: eight IQ4_NL-like 32-value sub-blocks (codebook by
    /// <see cref="Lookup16"/>), each sub-block's sdot lanes times its 6-bit scale (ls - 32) in int32, converted once and scaled by the
    /// activation scale, by d once per 256 values.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotIq4XsSdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var total = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            total = Iq4XsBlockSdot<TOps>(p + blk * 136, x, blk, total);
        }

        return Vector128.Sum(total);
    }

    /// <summary>Two rows of <see cref="DotIq4XsSdot{TOps}"/> in one pass (each row's arithmetic as alone).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotIq4XsSdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var total0 = Vector128<float>.Zero;
        var total1 = Vector128<float>.Zero;
        for (int blk = 0; blk < k / 256; blk++)
        {
            total0 = Iq4XsBlockSdot<TOps>(p0 + blk * 136, x, blk, total0);
            total1 = Iq4XsBlockSdot<TOps>(p1 + blk * 136, x, blk, total1);
        }

        r0 = Vector128.Sum(total0);
        r1 = Vector128.Sum(total1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Iq4XsBlockSdot<TOps>(byte* p, Q8Row x, int blk, Vector128<float> total)
        where TOps : struct, IIntDotSdotOps
    {
        var mask = Vector128.Create((byte)0x0F);
        var table = Iq4Codebook;
        sbyte* q = x.Q + blk * 256;
        float* laneScales = x.LaneScales + blk * 64;
        float d = Quant.H(p);
        uint sh = Unsafe.ReadUnaligned<ushort>(p + 2);
        uint sl = Unsafe.ReadUnaligned<uint>(p + 4);
        byte* qs = p + 8;
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        for (int ib = 0; ib < 8; ib += 2, qs += 32, q += 64, laneScales += 16, sh >>= 4, sl >>= 8)
        {
            // Sub-blocks ib and ib + 1: 16 code bytes each, low nibbles values 0..15, high nibbles 16..31.
            var b0 = Vector128.Load(qs);
            var b1 = Vector128.Load(qs + 16);
            var lanes0 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, Lookup16(table, b0 & mask), Vector128.Load(q)),
                Lookup16(table, Vector128.ShiftRightLogical(b0, 4)), Vector128.Load(q + 16));
            var lanes1 = TOps.Dot(TOps.Dot(Vector128<int>.Zero, Lookup16(table, b1 & mask), Vector128.Load(q + 32)),
                Lookup16(table, Vector128.ShiftRightLogical(b1, 4)), Vector128.Load(q + 48));
            int ls0 = (int)((sl & 0xF) | ((sh & 3) << 4)) - 32;
            int ls1 = (int)(((sl >> 4) & 0xF) | (((sh >> 2) & 3) << 4)) - 32;
            acc0 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes0 * ls0), Vector128.Load(laneScales), acc0);
            acc1 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(lanes1 * ls1), Vector128.Load(laneScales + 8), acc1);
        }

        return Vec128.FusedMultiplyAdd(acc0 + acc1, Vector128.Create(d), total);
    }

    /// <summary>
    /// Q4_1_G64 { f16 d; f16 m; u8 qs[32] } (#2353): two runs of Q4_1 codes (run 0 at +4, run 1 at +20) under the block head's scale and
    /// offset. Each run is <see cref="Q4_1SdotBlock"/>'s arithmetic on one activation block, run 0 on the even accumulators and run 1 on the
    /// odd ones, so the result is bit for bit <see cref="DotBlocks32Sdot{TOps, TBlock}"/> of the same row stored as Q4_1.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float DotQ4_1G64Sdot<TOps>(byte* p, Q8Row x, int k)
        where TOps : struct, IIntDotSdotOps
    {
        var acc0 = Vector128<float>.Zero;
        var acc1 = Vector128<float>.Zero;
        float mins0 = 0f;
        float mins1 = 0f;
        int blocks = k / BlockSize;
        for (int blk = 0; blk + 2 <= blocks; blk += 2, p += 36)
        {
            sbyte* q = x.Q + BlockSize * blk;
            Q4_1G64BlockSdot<TOps>(p, x, blk, Vector128.Load(q), Vector128.Load(q + 16), Vector128.Load(q + 32), Vector128.Load(q + 48),
                ref acc0, ref acc1, ref mins0, ref mins1);
        }

        return Vector128.Sum(acc0 + acc1) + (mins0 + mins1);
    }

    /// <summary>Two rows of <see cref="DotQ4_1G64Sdot{TOps}"/> in one pass: the activation codes loaded once per 64 values, each row's arithmetic as alone.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotQ4_1G64Sdotx2<TOps>(byte* p0, byte* p1, Q8Row x, int k, out float r0, out float r1)
        where TOps : struct, IIntDotSdotOps
    {
        var acc00 = Vector128<float>.Zero;
        var acc01 = Vector128<float>.Zero;
        var acc10 = Vector128<float>.Zero;
        var acc11 = Vector128<float>.Zero;
        float mins00 = 0f;
        float mins01 = 0f;
        float mins10 = 0f;
        float mins11 = 0f;
        int blocks = k / BlockSize;
        for (int blk = 0; blk + 2 <= blocks; blk += 2, p0 += 36, p1 += 36)
        {
            sbyte* q = x.Q + BlockSize * blk;
            var qa = Vector128.Load(q);
            var qb = Vector128.Load(q + 16);
            var qc = Vector128.Load(q + 32);
            var qd = Vector128.Load(q + 48);
            Q4_1G64BlockSdot<TOps>(p0, x, blk, qa, qb, qc, qd, ref acc00, ref acc01, ref mins00, ref mins01);
            Q4_1G64BlockSdot<TOps>(p1, x, blk, qa, qb, qc, qd, ref acc10, ref acc11, ref mins10, ref mins11);
        }

        r0 = Vector128.Sum(acc00 + acc01) + (mins00 + mins01);
        r1 = Vector128.Sum(acc10 + acc11) + (mins10 + mins11);
    }

    /// <summary>One Q4_1_G64 block (activation blocks <paramref name="blk"/> and <paramref name="blk"/> + 1): run 0 into <paramref name="acc0"/> / <paramref name="mins0"/>, run 1 into <paramref name="acc1"/> / <paramref name="mins1"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q4_1G64BlockSdot<TOps>(byte* p, Q8Row x, int blk, Vector128<sbyte> qa, Vector128<sbyte> qb, Vector128<sbyte> qc,
        Vector128<sbyte> qd, ref Vector128<float> acc0, ref Vector128<float> acc1, ref float mins0, ref float mins1)
        where TOps : struct, IIntDotSdotOps
    {
        float d = Q4_1SdotBlock.Scale(p);
        float m = Q4_1SdotBlock.Min(p);
        // Q4_1SdotBlock.Lanes reads the codes 4 bytes past its pointer: p for run 0 (+4), p + 16 for run 1 (+20).
        acc0 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(Q4_1SdotBlock.Lanes<TOps>(p, qa, qb)), BlockScale(x, blk) * d, acc0);
        acc1 = Vec128.FusedMultiplyAdd(Vector128.ConvertToSingle(Q4_1SdotBlock.Lanes<TOps>(p + 16, qc, qd)), BlockScale(x, blk + 1) * d, acc1);
        float* gs = x.GroupSums + 2 * blk;
        mins0 = MathF.FusedMultiplyAdd(m, gs[0] + gs[1], mins0);
        mins1 = MathF.FusedMultiplyAdd(m, gs[2] + gs[3], mins1);
    }
}
