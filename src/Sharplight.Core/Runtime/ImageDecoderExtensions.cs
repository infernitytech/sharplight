using Sharplight.Vision;

namespace Sharplight.Runtime;

/// <summary>Decoding image inputs to the <see cref="RgbImage"/> the vision models take through an optional <see cref="IImageDecoder"/>.</summary>
public static class ImageDecoderExtensions
{
    /// <summary>
    /// What a host without an <see cref="IImageDecoder"/> answers to an image input, naming the registration that adds one.
    /// </summary>
    public const string MissingDecoderMessage =
        "This host has no image decoder: register one with services.AddImageCodecs() (the Sharplight.ImageCodecs package) or services.AddSharplight().";

    extension(IImageDecoder decoder)
    {
        /// <summary>Decodes an encoded image file to 8-bit RGB (a gray image replicated into the three channels, transparency dropped).</summary>
        /// <param name="encoded">The encoded file.</param>
        /// <param name="maxPixels">Upper bound on width · height, checked on the header before the pixels are allocated; default no bound.</param>
        /// <param name="pool">The pool for the pixels when the decoder's result does not own pooled ones (<see langword="null"/>: <see cref="BufferPool.Shared"/>).</param>
        /// <returns>The image; it owns pooled pixels, so dispose it.</returns>
        /// <exception cref="InvalidDataException">The decoder returned something other than 3-channel pixels of the declared size.</exception>
        public RgbImage DecodeRgb(ReadOnlySpan<byte> encoded, long maxPixels = long.MaxValue, BufferPool? pool = null)
        {
            ArgumentNullException.ThrowIfNull(decoder);
            using var image = decoder.Decode(encoded, "rgb", maxPixels);
            if (image.Channels != 3 || image.Pixels.Length != 3L * image.Width * image.Height)
            {
                throw new InvalidDataException(
                    $"The image decoder returned {image.Channels} channels / {image.Pixels.Length} bytes for a {image.Width}x{image.Height} RGB image.");
            }

            // The decoder's pooled pixels move into the image without a copy.
            return new RgbImage(image.Width, image.Height, image.DetachPixels(pool));
        }
    }
}
