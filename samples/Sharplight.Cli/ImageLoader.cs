using Sharplight.ImageCodecs;
using Sharplight.Samples;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>Decodes image files into the raw RGB pixels the vision encoder takes.</summary>
internal static class ImageLoader
{
    public static List<RgbImage> Load(IEnumerable<string> paths)
    {
        var images = new List<RgbImage>();
        foreach (var path in paths)
        {
            images.Add(LoadOne(path));
        }

        return images;
    }

    private static RgbImage LoadOne(string path)
    {
        if (!File.Exists(path))
        {
            throw new SampleException($"Image '{path}' does not exist.");
        }

        try
        {
            return ImageCodec.Read(path);
        }
        catch (Exception error) when (error is InvalidDataException or NotSupportedException)
        {
            throw new SampleException($"Cannot decode image '{path}': {error.Message}", error);
        }
    }
}
