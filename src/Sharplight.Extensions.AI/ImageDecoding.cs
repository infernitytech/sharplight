using Microsoft.Extensions.AI;
using Sharplight.Vision;

namespace Sharplight.Extensions.AI;

internal static class ImageDecoding
{
    public static RgbImage DecodeWithStb(DataContent content)
    {
        var img = StbImageSharp.ImageResult.FromMemory(content.Data.ToArray(), StbImageSharp.ColorComponents.RedGreenBlue);
        return new RgbImage(img.Width, img.Height, img.Data);
    }
}
