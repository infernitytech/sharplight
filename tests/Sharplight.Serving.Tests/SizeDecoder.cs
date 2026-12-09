using Sharplight.Runtime;

namespace Sharplight.Serving.Tests;

/// <summary>
/// An image "decoder" whose file is two bytes, width and height: returns black pixels in caller memory, so <c>DecodeRgb</c> copies them into the
/// pool it is given (#2714). A zero size fails.
/// </summary>
internal sealed class SizeDecoder : IImageDecoder
{
    public ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels)
    {
        if (encoded.Length != 2 || encoded[0] == 0 || encoded[1] == 0)
        {
            throw new InvalidDataException("Not a size.");
        }

        return new ImageDecodeResult(encoded[0], encoded[1], 3, new byte[3 * encoded[0] * encoded[1]]);
    }
}
