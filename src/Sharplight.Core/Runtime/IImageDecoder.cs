namespace Sharplight.Runtime;

/// <summary>
/// Decodes encoded image files for the IR <c>ImageDecode</c> op (<c>StandardOps.ImageDecode</c>, an ONNX <c>ImageDecoder</c> of runtime
/// bytes). The execution providers carry no image codecs themselves (#933): <c>Sharplight.Import.Onnx</c> registers its implementation
/// (<c>OnnxImageDecoder</c>, over <c>Sharplight.ImageCodecs</c>) in <c>AddOnnxImporter()</c>, and <c>AddCpuProvider()</c> hands the
/// registered decoder to the CPU provider; without one the CPU provider rejects the op. Implementations are thread safe.
/// </summary>
public interface IImageDecoder
{
    /// <summary>Decodes <paramref name="encoded"/>.</summary>
    /// <param name="encoded">The encoded file (JPEG, PNG, ...).</param>
    /// <param name="pixelFormat">The op's <c>pixel_format</c> attribute: <c>rgb</c>, <c>bgr</c> or <c>grayscale</c>.</param>
    /// <param name="maxPixels">Upper bound on height · width; a larger image must fail on its header, before the pixel buffers are allocated.</param>
    /// <returns>The decoded image.</returns>
    public ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels);
}
