using Sharplight.Import.Onnx.Images;

namespace Sharplight.Import.Onnx;

// ImageDecoder (opset 20): the decoded image's shape depends on the encoded bytes, so the op folds at import when the bytes are a
// constant (an initializer, or a graph input pinned through OnnxImportOptions.ConstantInputs). Formats: see ImageCodecs.
internal static partial class OnnxFold
{
    private static OnnxConst FoldImageDecoder(OnnxNode n, IReadOnlyList<OnnxConst?> ins)
    {
        var encoded = Input(n, ins, 0);
        if (encoded.ElemType != OnnxType.UInt8)
        {
            throw new InvalidDataException($"ImageDecoder expects uint8 bytes, got {OnnxType.Name(encoded.ElemType)}");
        }

        var image = ImageCodecs.Decode(encoded.Bytes());
        string format = n.Str("pixel_format", "RGB");
        var pixels = format switch
        {
            "RGB" => ToColor(image, bgr: false),
            "BGR" => ToColor(image, bgr: true),
            "Grayscale" => ToGray(image),
            _ => throw new NotSupportedException($"ImageDecoder pixel_format {format}"),
        };
        long channels = format == "Grayscale" ? 1 : 3;
        return OnnxConst.FromBytes(OnnxType.UInt8, [image.Height, image.Width, channels], pixels);
    }

    /// <summary>RGB or BGR pixels; a gray image is replicated into the three channels.</summary>
    private static byte[] ToColor(DecodedImage image, bool bgr)
    {
        long pixels = (long)image.Width * image.Height;
        var result = new byte[pixels * 3];
        for (long p = 0; p < pixels; p++)
        {
            byte r, g, b;
            if (image.Channels == 1)
            {
                r = g = b = image.Pixels[p];
            }
            else
            {
                r = image.Pixels[p * image.Channels];
                g = image.Pixels[(p * image.Channels) + 1];
                b = image.Pixels[(p * image.Channels) + 2];
            }

            result[p * 3] = bgr ? b : r;
            result[(p * 3) + 1] = g;
            result[(p * 3) + 2] = bgr ? r : b;
        }

        return result;
    }

    /// <summary>Gray pixels; color is converted with ITU-R 601-2 luma in Pillow's fixed point (<c>convert("L")</c>, the reference's choice).</summary>
    private static byte[] ToGray(DecodedImage image)
    {
        if (image.Channels == 1)
        {
            return image.Pixels;
        }

        long pixels = (long)image.Width * image.Height;
        var result = new byte[pixels];
        for (long p = 0; p < pixels; p++)
        {
            long at = p * image.Channels;
            result[p] = (byte)(((image.Pixels[at] * 19595) + (image.Pixels[at + 1] * 38470) + (image.Pixels[at + 2] * 7471) + 0x8000) >> 16);
        }

        return result;
    }
}
