using Microsoft.Extensions.AI;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Decoding of image <see cref="DataContent"/>: the package carries no codecs (#2335), so images go through a decoder the host supplies (the
/// engine's <see cref="IImageDecoder"/>, e.g. <c>services.AddImageCodecs()</c>), and without one only PNG is read (<see cref="PngCodec"/>).
/// </summary>
internal static class ImageDecoding
{
    /// <summary>The delegate form of <paramref name="decoder"/>, or null without one.</summary>
    public static Func<DataContent, RgbImage>? From(IImageDecoder? decoder)
        => decoder is null ? null : content => decoder.DecodeRgb(content.Data.Span);

    /// <summary>Decodes <paramref name="content"/> with <paramref name="decoder"/>; without one, a PNG with the built-in PNG decoder.</summary>
    /// <exception cref="NotSupportedException">There is no decoder and the image is not a PNG.</exception>
    public static RgbImage Decode(DataContent content, Func<DataContent, RgbImage>? decoder)
    {
        if (decoder is not null)
        {
            return decoder(content);
        }

        if (!PngCodec.IsPng(content.Data.Span))
        {
            throw new NotSupportedException(
                $"The image ({content.MediaType}) can't be decoded: without an image decoder only PNG images are read. Register one with "
                + "services.AddImageCodecs() (the Sharplight.ImageCodecs package) or services.AddSharplight() before the client, or pass one "
                + $"({nameof(SharplightChatClientOptions)}.{nameof(SharplightChatClientOptions.ImageDecoder)}, the {nameof(SharplightImageGenerator)} constructor).");
        }

        return PngCodec.Decode(content.Data.Span);
    }
}
