using System.Runtime.InteropServices;
using Microsoft.Extensions.AI;
using Sharplight.Vision;

namespace Sharplight.Extensions.AI;

internal static class ImageDecoding
{
    public static RgbImage DecodeWithStb(DataContent content)
    {
        // StbImageSharp takes an array: the content's own array when its data is a whole one (the usual case), a copy only otherwise (#1517).
        byte[] bytes = MemoryMarshal.TryGetArray(content.Data, out var segment) && segment.Offset == 0 && segment.Count == segment.Array!.Length
            ? segment.Array
            : content.Data.ToArray();
        var img = StbImageSharp.ImageResult.FromMemory(bytes, StbImageSharp.ColorComponents.RedGreenBlue);
        return new RgbImage(img.Width, img.Height, img.Data);
    }
}
