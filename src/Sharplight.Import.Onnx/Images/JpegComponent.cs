namespace Sharplight.Import.Onnx.Images;

/// <summary>One color component of a JPEG frame: sampling factors, coefficient storage and decoder state.</summary>
internal sealed class JpegComponent
{
    /// <summary>Creates a component from its SOF entry.</summary>
    public JpegComponent(int id, int horizontalSampling, int verticalSampling, int quantizationTable)
    {
        Id = id;
        HorizontalSampling = horizontalSampling;
        VerticalSampling = verticalSampling;
        QuantizationTable = quantizationTable;
    }

    /// <summary>Component identifier from the SOF marker.</summary>
    public int Id { get; }

    /// <summary>Horizontal sampling factor (1..4).</summary>
    public int HorizontalSampling { get; }

    /// <summary>Vertical sampling factor (1..4).</summary>
    public int VerticalSampling { get; }

    /// <summary>Index of the quantization table (0..3).</summary>
    public int QuantizationTable { get; }

    /// <summary>Quantization table (natural order) latched at the first scan containing the component, as libjpeg does.</summary>
    public ushort[]? Quantization { get; set; }

    /// <summary>Width of the component in samples, libjpeg's <c>downsampled_width</c> = ceil(image width * h / hmax).</summary>
    public int Width { get; set; }

    /// <summary>Height of the component in samples, ceil(image height * v / vmax).</summary>
    public int Height { get; set; }

    /// <summary>Blocks per row, padded to whole MCUs.</summary>
    public int BlocksPerLine { get; set; }

    /// <summary>Block rows, padded to whole MCUs.</summary>
    public int BlocksPerColumn { get; set; }

    /// <summary>Quantized coefficients, 64 per block in natural order, blocks row-major.</summary>
    public short[] Coefficients { get; set; } = [];

    /// <summary>DC Huffman table index for the current scan.</summary>
    public int DcTable { get; set; }

    /// <summary>AC Huffman table index for the current scan.</summary>
    public int AcTable { get; set; }

    /// <summary>DC predictor of the current scan.</summary>
    public int DcPredictor { get; set; }

    /// <summary>Coefficient span of the block at block column <paramref name="column"/>, block row <paramref name="row"/>.</summary>
    public Span<short> Block(int column, int row)
    {
        return Coefficients.AsSpan(((row * BlocksPerLine) + column) * 64, 64);
    }
}
