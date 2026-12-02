namespace Sharplight.Runtime;

/// <summary>
/// The image decoder behind the IR <c>ImageDecode</c> op (<c>StandardOps.ImageDecode</c>, an ONNX <c>ImageDecoder</c> of runtime bytes).
/// The execution providers don't carry image codecs themselves (#933): <c>Sharplight.Import.Onnx</c> registers the decoders of
/// <c>Sharplight.ImageCodecs</c> when it emits the op and in <c>AddOnnxImporter()</c>; hosts that run such graphs without the ONNX importer
/// (a saved graph, a hand-built one) call <c>OnnxImageDecoding.Register()</c> or set <see cref="Decoder"/> themselves.
/// </summary>
public static class ImageDecodeKernel
{
    private static volatile ImageDecodeFunction? s_decoder;

    /// <summary>The registered decoder, or <see langword="null"/> when none is (the op is then unsupported).</summary>
    public static ImageDecodeFunction? Decoder
    {
        get => s_decoder;
        set => s_decoder = value;
    }

    /// <summary>Why the op can't run here: <see langword="null"/> when a decoder is registered.</summary>
    public static string? MissingDecoderReason => s_decoder is null
        ? "ImageDecode needs an image decoder: load the graph through Sharplight.Import.Onnx (AddOnnxImporter) or call OnnxImageDecoding.Register()"
        : null;

    /// <summary>Decodes <paramref name="encoded"/> with the registered <see cref="Decoder"/>.</summary>
    /// <param name="encoded">The encoded file.</param>
    /// <param name="pixelFormat"><c>rgb</c>, <c>bgr</c> or <c>grayscale</c>.</param>
    /// <param name="maxPixels">Upper bound on height · width, checked on the header.</param>
    /// <returns>The decoded image.</returns>
    /// <exception cref="NotSupportedException">No decoder is registered.</exception>
    public static ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels) =>
        s_decoder is { } decoder ? decoder(encoded, pixelFormat, maxPixels) : throw new NotSupportedException(MissingDecoderReason);
}
