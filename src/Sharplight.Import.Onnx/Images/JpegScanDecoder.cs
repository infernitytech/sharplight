using System.Runtime.CompilerServices;

namespace Sharplight.Import.Onnx.Images;

/// <summary>
/// Huffman-decodes one JPEG scan (sequential, or one progressive pass with spectral selection and successive approximation,
/// following libjpeg's jdhuff.c / jdphuff.c) into the components' coefficient arrays.
/// </summary>
internal sealed class JpegScanDecoder
{
    /// <summary>Zigzag position to natural (row-major) coefficient index; positions past 63 absorb corrupt run lengths.</summary>
    internal static readonly int[] NaturalOrder =
    [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
        63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    ];

    private readonly JpegFrame frame;
    private readonly JpegComponent[] components;
    private readonly JpegHuffmanTable?[] dcTables;
    private readonly JpegHuffmanTable?[] acTables;
    private readonly JpegBitReader reader;
    private readonly int spectralStart;
    private readonly int spectralEnd;
    private readonly int approximationHigh;
    private readonly int approximationLow;
    private int endOfBandRun;

    /// <summary>Prepares decoding of a scan whose entropy-coded data starts at <paramref name="start"/>.</summary>
    public JpegScanDecoder(
        JpegFrame frame,
        JpegComponent[] components,
        JpegHuffmanTable?[] dcTables,
        JpegHuffmanTable?[] acTables,
        byte[] data,
        int start,
        (int Start, int End, int High, int Low) selection)
    {
        this.frame = frame;
        this.components = components;
        this.dcTables = dcTables;
        this.acTables = acTables;
        reader = new JpegBitReader(data, start);
        (spectralStart, spectralEnd, approximationHigh, approximationLow) = selection;
    }

    /// <summary>Decodes the scan and returns the offset of the first byte after its entropy-coded data.</summary>
    /// <param name="restartInterval">MCUs between restart markers, 0 for none.</param>
    public int Decode(int restartInterval)
    {
        foreach (JpegComponent component in components)
        {
            component.DcPredictor = 0;
        }

        bool interleaved = components.Length > 1;
        JpegComponent single = components[0];
        int mcusPerLine = interleaved ? frame.McusPerLine : (single.Width + 7) / 8;
        int mcuRows = interleaved ? frame.McuRows : (single.Height + 7) / 8;
        int mcuCount = mcusPerLine * mcuRows;
        for (int mcu = 0; mcu < mcuCount; mcu++)
        {
            if (restartInterval > 0 && mcu > 0 && mcu % restartInterval == 0)
            {
                reader.Restart();
                endOfBandRun = 0;
                foreach (JpegComponent component in components)
                {
                    component.DcPredictor = 0;
                }
            }

            int mcuColumn = mcu % mcusPerLine;
            int mcuRow = mcu / mcusPerLine;
            if (interleaved)
            {
                DecodeInterleavedMcu(mcuColumn, mcuRow);
            }
            else
            {
                DecodeBlock(single, single.Block(mcuColumn, mcuRow));
            }
        }

        reader.Finish();
        return reader.Position;
    }

    private void DecodeInterleavedMcu(int mcuColumn, int mcuRow)
    {
        foreach (JpegComponent component in components)
        {
            for (int v = 0; v < component.VerticalSampling; v++)
            {
                for (int h = 0; h < component.HorizontalSampling; h++)
                {
                    int column = (mcuColumn * component.HorizontalSampling) + h;
                    int row = (mcuRow * component.VerticalSampling) + v;
                    DecodeBlock(component, component.Block(column, row));
                }
            }
        }
    }

    private void DecodeBlock(JpegComponent component, Span<short> block)
    {
        if (!frame.Progressive)
        {
            DecodeSequential(component, block);
        }
        else if (spectralStart == 0)
        {
            DecodeDc(component, block);
        }
        else if (approximationHigh == 0)
        {
            DecodeAcFirst(component, block);
        }
        else
        {
            DecodeAcRefine(component, block);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeSequential(JpegComponent component, Span<short> block)
    {
        JpegHuffmanTable dc = Table(dcTables, component.DcTable);
        JpegHuffmanTable ac = Table(acTables, component.AcTable);
        int category = dc.Decode(reader);
        component.DcPredictor += reader.ReceiveExtend(category);
        block[0] = (short)component.DcPredictor;
        for (int k = 1; k < 64; k++)
        {
            int symbol = ac.Decode(reader);
            int run = symbol >> 4;
            int size = symbol & 15;
            if (size == 0)
            {
                if (run != 15)
                {
                    break;
                }

                k += 15;
                continue;
            }

            k += run;
            block[NaturalOrder[k]] = (short)reader.ReceiveExtend(size);
        }
    }

    private void DecodeDc(JpegComponent component, Span<short> block)
    {
        if (approximationHigh != 0)
        {
            if (reader.ReadBit() != 0)
            {
                block[0] |= (short)(1 << approximationLow);
            }

            return;
        }

        int category = Table(dcTables, component.DcTable).Decode(reader);
        component.DcPredictor += reader.ReceiveExtend(category);
        block[0] = (short)(component.DcPredictor << approximationLow);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeAcFirst(JpegComponent component, Span<short> block)
    {
        if (endOfBandRun > 0)
        {
            endOfBandRun--;
            return;
        }

        JpegHuffmanTable ac = Table(acTables, component.AcTable);
        for (int k = spectralStart; k <= spectralEnd; k++)
        {
            int symbol = ac.Decode(reader);
            int run = symbol >> 4;
            int size = symbol & 15;
            if (size != 0)
            {
                k += run;
                block[NaturalOrder[k]] = (short)(reader.ReceiveExtend(size) << approximationLow);
                continue;
            }

            if (run != 15)
            {
                endOfBandRun = (1 << run) - 1;
                if (run > 0)
                {
                    endOfBandRun += reader.ReadBits(run);
                }

                break;
            }

            k += 15;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void DecodeAcRefine(JpegComponent component, Span<short> block)
    {
        int plusOne = 1 << approximationLow;
        int minusOne = -1 << approximationLow;
        int k = spectralStart;
        if (endOfBandRun == 0)
        {
            JpegHuffmanTable ac = Table(acTables, component.AcTable);
            for (; k <= spectralEnd; k++)
            {
                int symbol = ac.Decode(reader);
                int run = symbol >> 4;
                int size = symbol & 15;
                int value = 0;
                if (size != 0)
                {
                    value = reader.ReadBit() != 0 ? plusOne : minusOne;
                }
                else if (run != 15)
                {
                    endOfBandRun = 1 << run;
                    if (run > 0)
                    {
                        endOfBandRun += reader.ReadBits(run);
                    }

                    break;
                }

                // Skip `run` zero-history coefficients, refining the nonzero ones passed on the way.
                while (k <= spectralEnd)
                {
                    int index = NaturalOrder[k];
                    if (block[index] != 0)
                    {
                        RefineCoefficient(block, index, plusOne, minusOne);
                    }
                    else
                    {
                        if (run == 0)
                        {
                            break;
                        }

                        run--;
                    }

                    k++;
                }

                if (value != 0)
                {
                    block[NaturalOrder[k]] = (short)value;
                }
            }
        }

        if (endOfBandRun > 0)
        {
            for (; k <= spectralEnd; k++)
            {
                int index = NaturalOrder[k];
                if (block[index] != 0)
                {
                    RefineCoefficient(block, index, plusOne, minusOne);
                }
            }

            endOfBandRun--;
        }
    }

    private void RefineCoefficient(Span<short> block, int index, int plusOne, int minusOne)
    {
        if (reader.ReadBit() == 0 || (block[index] & plusOne) != 0)
        {
            return;
        }

        block[index] += (short)(block[index] >= 0 ? plusOne : minusOne);
    }

    private static JpegHuffmanTable Table(JpegHuffmanTable?[] tables, int index)
    {
        return tables[index] ?? throw new InvalidDataException($"JPEG: scan references undefined Huffman table {index}");
    }
}
