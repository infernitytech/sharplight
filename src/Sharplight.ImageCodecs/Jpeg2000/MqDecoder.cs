using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// The MQ arithmetic decoder (T.800 Annex C) with the 19 EBCOT contexts. Bytes past the end of a segment read as 0xFF, which is what a
/// terminating marker would supply. The hot coding passes copy the registers (<see cref="A"/>, <see cref="C"/>, <see cref="Counter"/>,
/// <see cref="Position"/>) into locals and decode with the inlined <see cref="Decode(int, byte*, ref uint, ref uint, ref int, ref int)"/>,
/// as OpenJPEG's macros do, so the registers stay in CPU registers for a whole pass.
/// </summary>
internal sealed unsafe class MqDecoder
{
    /// <summary>Number of contexts used by tier-1 decoding.</summary>
    public const int ContextCount = 19;

    /// <summary>The run-length (aggregation) context.</summary>
    public const int RunLengthContext = 17;

    /// <summary>The uniform context.</summary>
    public const int UniformContext = 18;

    /// <summary>Bytes of 0xFF after the copied segment: BYTEIN reads at most one byte past the end.</summary>
    private const int Padding = 2;

    private static readonly ushort[] Probabilities =
    [
        0x5601, 0x3401, 0x1801, 0x0AC1, 0x0521, 0x0221, 0x5601, 0x5401, 0x4801, 0x3801, 0x3001, 0x2401,
        0x1C01, 0x1601, 0x5601, 0x5401, 0x5101, 0x4801, 0x3801, 0x3401, 0x3001, 0x2801, 0x2401, 0x2201,
        0x1C01, 0x1801, 0x1601, 0x1401, 0x1201, 0x1101, 0x0AC1, 0x09C1, 0x08A1, 0x0521, 0x0441, 0x02A1,
        0x0221, 0x0141, 0x0111, 0x0085, 0x0049, 0x0025, 0x0015, 0x0009, 0x0005, 0x0001, 0x5601,
    ];

    private static readonly byte[] NextIfMps =
    [
        1, 2, 3, 4, 5, 38, 7, 8, 9, 10, 11, 12, 13, 29, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
        25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 45, 46,
    ];

    private static readonly byte[] NextIfLps =
    [
        1, 6, 9, 12, 29, 33, 6, 14, 14, 14, 17, 18, 20, 21, 14, 14, 15, 16, 17, 18, 19, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 46,
    ];

    private static readonly bool[] SwitchesMps =
    [
        true, false, false, false, false, false, true, false, false, false, false, false, false, false, true, false,
        false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
        false, false, false, false, false, false, false, false, false, false, false, false, false, false, false,
    ];

    /// <summary>
    /// Per combined context value <c>state &lt;&lt; 1 | mps</c>: Qe in bits 0-15, the combined value after an MPS in bits 16-23 and after
    /// an LPS (MPS already switched where Table C.2 says so) in bits 24-31. Native memory that lives as long as the process, so the
    /// JIT folds the address into the passes as a constant.
    /// </summary>
    private static readonly uint* Transitions = BuildTransitions();

    /// <summary>
    /// The contexts (<c>state &lt;&lt; 1 | mps</c>, indexed by context number) in the first <see cref="ContextBytes"/> bytes, then the
    /// current segment followed by <see cref="Padding"/> bytes of 0xFF. Pinned, so the passes address contexts and data from one pointer.
    /// </summary>
    private byte[] buffer = GC.AllocateArray<byte>(256, pinned: true);

    /// <summary>Bytes before the segment data in the buffer, holding the contexts.</summary>
    public const int ContextBytes = 32;

    /// <summary>The first byte of the current segment; the contexts are the <see cref="ContextBytes"/> bytes before it.</summary>
    public byte* Data => (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buffer)) + ContextBytes;

    /// <summary>The A register.</summary>
    public uint A { get; set; }

    /// <summary>The C register.</summary>
    public uint C { get; set; }

    /// <summary>The bit counter CT.</summary>
    public int Counter { get; set; }

    /// <summary>The position of the current byte in <see cref="Data"/>.</summary>
    public int Position { get; set; }

    /// <summary>Sets all contexts to their initial states (T.800 Table D.7).</summary>
    public void ResetContexts()
    {
        Array.Clear(buffer, 0, ContextCount);
        buffer[0] = 4 << 1;
        buffer[RunLengthContext] = 3 << 1;
        buffer[UniformContext] = 46 << 1;
    }

    /// <summary>Starts decoding <paramref name="segment"/> (INITDEC); contexts are kept.</summary>
    public void Start(ReadOnlySpan<byte> segment)
    {
        int needed = ContextBytes + segment.Length + Padding;
        if (buffer.Length < needed)
        {
            var larger = GC.AllocateArray<byte>(Math.Max(needed, buffer.Length * 2), pinned: true);
            buffer.AsSpan(0, ContextBytes).CopyTo(larger);
            buffer = larger;
        }

        segment.CopyTo(buffer.AsSpan(ContextBytes));
        buffer[ContextBytes + segment.Length] = 0xFF;
        buffer[ContextBytes + segment.Length + 1] = 0xFF;
        byte* data = Data;
        uint c = (uint)data[0] << 16;
        int counter = 0;
        int position = 0;
        ByteIn(data, ref c, ref counter, ref position);
        A = 0x8000;
        C = c << 7;
        Counter = counter - 7;
        Position = position;
    }

    /// <summary>Decodes one decision in context <paramref name="context"/> with the registers held in this object (for rare decisions).</summary>
    public int Decode(int context)
    {
        uint a = A;
        uint c = C;
        int counter = Counter;
        int position = Position;
        int bit = Decode(context, Data, ref a, ref c, ref counter, ref position);
        A = a;
        C = c;
        Counter = counter;
        Position = position;
        return bit;
    }

    /// <summary>
    /// Decodes one binary decision (DECODE of T.800 C.3.2 with MPS / LPS exchange and RENORMD) in context <paramref name="context"/> (stored before <paramref name="data"/>),
    /// with the registers in the caller's locals.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int Decode(int context, byte* data, ref uint a, ref uint c, ref int counter, ref int position)
    {
        // Branch-free form of the MPS / LPS paths with their conditional exchanges: low bit-plane decisions are close to 50 / 50, so
        // branches on them mispredict about every other time.
        byte* slot = data - ContextBytes + context;
        uint value = *slot;
        uint entry = Transitions[value];
        uint probability = entry & 0xFFFF;
        uint lps = ((c >> 16) - probability) >> 31;
        uint lpsMask = 0 - lps;
        uint reduced = a - probability;
        uint exchange = (reduced - probability) >> 31;
        uint flip = lps ^ exchange;
        a = (reduced & ~lpsMask) | (probability & lpsMask);
        c -= (probability << 16) & ~lpsMask;

        // RENORMD. A renormalization (A below 0x8000, always after an LPS) moves the context to its MPS or LPS successor (MPS switched
        // there). Without a byte boundary inside the shift, the bit-by-bit loop reduces to one shift.
        int shift = System.Numerics.BitOperations.LeadingZeroCount(a) - 16;
        uint next = (entry >> (int)(16 + (flip << 3))) & 0xFF;
        uint keep = (uint)((shift - 1) >> 31);
        *slot = (byte)((value & keep) | (next & ~keep));
        if (shift <= counter)
        {
            a <<= shift;
            c <<= shift;
            counter -= shift;
        }
        else
        {
            do
            {
                if (counter == 0)
                {
                    ByteIn(data, ref c, ref counter, ref position);
                }

                a <<= 1;
                c <<= 1;
                counter--;
            }
            while (a < 0x8000);
        }

        return (int)((value & 1) ^ flip);
    }

    /// <summary>BYTEIN (T.800 C.3.4); the 0xFF padding makes the end of the segment look like a marker.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ByteIn(byte* data, ref uint c, ref int counter, ref int position)
    {
        if (data[position] == 0xFF)
        {
            if (data[position + 1] > 0x8F)
            {
                c += 0xFF00;
                counter = 8;
            }
            else
            {
                position++;
                c += (uint)data[position] << 9;
                counter = 7;
            }
        }
        else
        {
            position++;
            c += (uint)data[position] << 8;
            counter = 8;
        }
    }

    /// <summary>Builds <see cref="Transitions"/> from Table C.2.</summary>
    private static uint* BuildTransitions()
    {
        var table = (uint*)NativeMemory.Alloc((nuint)(Probabilities.Length * 2 * sizeof(uint)));
        for (int state = 0; state < Probabilities.Length; state++)
        {
            for (int mps = 0; mps < 2; mps++)
            {
                int afterMps = (NextIfMps[state] << 1) | mps;
                int afterLps = (NextIfLps[state] << 1) | (SwitchesMps[state] ? 1 - mps : mps);
                table[(state << 1) | mps] = Probabilities[state] | ((uint)afterMps << 16) | ((uint)afterLps << 24);
            }
        }

        return table;
    }
}
