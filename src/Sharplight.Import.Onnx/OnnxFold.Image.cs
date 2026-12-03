using Sharplight.ImageCodecs;

namespace Sharplight.Import.Onnx;

// ImageDecoder (opset 20) of constant bytes (an initializer, or a graph input pinned through OnnxImportOptions.ConstantInputs) folds at
// import; runtime bytes become the IR ImageDecode op (OnnxTranslator.Image.cs). Formats: see Sharplight.ImageCodecs.ImageCodec.
internal static partial class OnnxFold
{
    private static OnnxConst FoldImageDecoder(OnnxNode n, IReadOnlyList<OnnxConst?> ins)
    {
        var encoded = Input(n, ins, 0);
        if (encoded.ElemType != OnnxType.UInt8)
        {
            throw new InvalidDataException($"ImageDecoder expects uint8 bytes, got {OnnxType.Name(encoded.ElemType)}");
        }

        var image = ImageCodec.DecodeSamples(encoded.Bytes(), ImageDecoderPixelFormat(n));
        return OnnxConst.FromBytes(OnnxType.UInt8, [image.Height, image.Width, image.Channels], image.Pixels.ToArray());
    }

    /// <summary>The <c>pixel_format</c> attribute of an ImageDecoder node.</summary>
    internal static ImagePixelFormat ImageDecoderPixelFormat(OnnxNode n)
    {
        string format = n.Str("pixel_format", "RGB");
        return format switch
        {
            "RGB" => ImagePixelFormat.Rgb,
            "BGR" => ImagePixelFormat.Bgr,
            "Grayscale" => ImagePixelFormat.Grayscale,
            _ => throw new NotSupportedException($"ImageDecoder pixel_format {format}"),
        };
    }
}
