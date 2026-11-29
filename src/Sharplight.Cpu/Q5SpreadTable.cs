using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Sharplight.Cpu;

/// <summary>
/// llama.cpp's <c>table_b2b_1</c> form of <see cref="IQ5Spread"/>: a 2 KiB table maps each qh byte to the 8 offset bytes of its 8 values,
/// so the spread is one 64-bit load per 8 values; the byte extracts and loads run on the integer / load pipes, not the vector pipes.
/// </summary>
internal readonly unsafe struct Q5SpreadTable : IQ5Spread
{
    /// <summary>Byte i of entry b is 0x10 where bit i of b is clear, 0 where set (64-byte aligned, never freed).</summary>
    private static readonly ulong* s_table = Create();

    /// <inheritdoc/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Spread(byte* qh, out Vector128<sbyte> low, out Vector128<sbyte> high)
    {
        ulong* t = s_table;
        if (AdvSimd.Arm64.IsSupported)
        {
            // ldr d + ld1 {v.d}[1]: the second half straight from the table into the lane.
            low = AdvSimd.LoadAndInsertScalar(Vector128.CreateScalarUnsafe(t[qh[0]]), 1, t + qh[1]).AsSByte();
            high = AdvSimd.LoadAndInsertScalar(Vector128.CreateScalarUnsafe(t[qh[2]]), 1, t + qh[3]).AsSByte();
        }
        else
        {
            low = Vector128.Create(t[qh[0]], t[qh[1]]).AsSByte();
            high = Vector128.Create(t[qh[2]], t[qh[3]]).AsSByte();
        }
    }

    private static ulong* Create()
    {
        var t = (ulong*)NativeMemory.AlignedAlloc(256 * sizeof(ulong), 64);
        for (int b = 0; b < 256; b++)
        {
            ulong e = 0;
            for (int i = 0; i < 8; i++)
            {
                if ((b >> i & 1) == 0)
                {
                    e |= 0x10UL << (8 * i);
                }
            }

            t[b] = e;
        }

        return t;
    }
}
