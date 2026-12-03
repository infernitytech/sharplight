namespace Sharplight.Runtime;

/// <summary>
/// Decodes encoded image files (JPEG, PNG, ...): the one codec hook of the engine, which carries no image codecs itself (#933, #1055). It serves the
/// IR <c>ImageDecode</c> op (<c>StandardOps.ImageDecode</c>, an ONNX <c>ImageDecoder</c> of runtime bytes; <c>AddCpuProvider()</c> hands the
/// registered decoder to the CPU provider, which rejects the op without one) and the image inputs of served requests (chat image parts in
/// <c>Sharplight.Hosting</c>, visual document embeddings in <c>Sharplight.AspNetCore</c>; <see cref="ImageDecoderExtensions.DecodeRgb"/>).
/// <c>services.AddImageCodecs()</c> of <c>Sharplight.ImageCodecs</c> registers the implementation over its decoders (<c>AddSharplight()</c> includes
/// it; <c>AddOnnxImporter()</c> registers <c>OnnxImageDecoder</c> over the same codecs), so a text-only host that never registers it ships no codecs. Implementations are thread safe.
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
