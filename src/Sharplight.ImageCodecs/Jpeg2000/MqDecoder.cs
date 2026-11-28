namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>
/// The MQ arithmetic decoder (T.800 Annex C) with the 19 EBCOT contexts. Bytes past the end of a segment read as 0xFF,
/// which is what a terminating marker would supply.
/// </summary>
internal sealed class MqDecoder
{
    /// <summary>Number of contexts used by tier-1 decoding.</summary>
    public const int ContextCount = 19;

    /// <summary>The run-length (aggregation) context.</summary>
    public const int RunLengthContext = 17;

    /// <summary>The uniform context.</summary>
    public const int UniformContext = 18;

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

    private readonly byte[] states = new byte[ContextCount];
    private readonly byte[] mostProbableSymbols = new byte[ContextCount];
    private byte[] data = [];
    private int position;
    private int end;
    private uint c;
    private uint a;
    private int counter;

    /// <summary>Sets all contexts to their initial states (T.800 Table D.7).</summary>
    public void ResetContexts()
    {
        Array.Clear(states);
        Array.Clear(mostProbableSymbols);
        states[0] = 4;
        states[RunLengthContext] = 3;
        states[UniformContext] = 46;
    }

    /// <summary>Starts decoding the segment <paramref name="start"/>..<paramref name="start"/>+<paramref name="length"/> (INITDEC); contexts are kept.</summary>
    public void Start(byte[] segmentData, int start, int length)
    {
        data = segmentData;
        position = start;
        end = start + length;
        c = (uint)ByteAt(position) << 16;
        ByteIn();
        c <<= 7;
        counter -= 7;
        a = 0x8000;
    }

    /// <summary>Decodes one binary decision in context <paramref name="context"/>.</summary>
    public int Decode(int context)
    {
        int state = states[context];
        uint probability = Probabilities[state];
        int symbol = mostProbableSymbols[context];
        a -= probability;
        if ((c >> 16) < probability)
        {
            symbol = ExchangeAfterLps(context, state, probability, symbol);
            Renormalize();
        }
        else
        {
            c -= probability << 16;
            if ((a & 0x8000) == 0)
            {
                symbol = ExchangeAfterMps(context, state, probability, symbol);
                Renormalize();
            }
        }

        return symbol;
    }

    /// <summary>LPS_EXCHANGE of T.800 C.3.2.</summary>
    private int ExchangeAfterLps(int context, int state, uint probability, int symbol)
    {
        bool conditionalExchange = a < probability;
        a = probability;
        if (conditionalExchange)
        {
            states[context] = NextIfMps[state];
            return symbol;
        }

        SwitchState(context, state);
        return 1 - symbol;
    }

    /// <summary>MPS_EXCHANGE of T.800 C.3.2.</summary>
    private int ExchangeAfterMps(int context, int state, uint probability, int symbol)
    {
        if (a < probability)
        {
            SwitchState(context, state);
            return 1 - symbol;
        }

        states[context] = NextIfMps[state];
        return symbol;
    }

    /// <summary>Moves a context to its LPS successor, flipping the MPS where the table says so.</summary>
    private void SwitchState(int context, int state)
    {
        if (SwitchesMps[state])
        {
            mostProbableSymbols[context] ^= 1;
        }

        states[context] = NextIfLps[state];
    }

    /// <summary>RENORMD.</summary>
    private void Renormalize()
    {
        do
        {
            if (counter == 0)
            {
                ByteIn();
            }

            a <<= 1;
            c <<= 1;
            counter--;
        }
        while (a < 0x8000);
    }

    /// <summary>BYTEIN (T.800 C.3.4).</summary>
    private void ByteIn()
    {
        if (ByteAt(position) == 0xFF)
        {
            if (ByteAt(position + 1) > 0x8F)
            {
                c += 0xFF00;
                counter = 8;
            }
            else
            {
                position++;
                c += (uint)ByteAt(position) << 9;
                counter = 7;
            }
        }
        else
        {
            position++;
            c += (uint)ByteAt(position) << 8;
            counter = 8;
        }
    }

    /// <summary>The segment byte at <paramref name="index"/>, or 0xFF past its end.</summary>
    private int ByteAt(int index)
    {
        return index < end ? data[index] : 0xFF;
    }
}
