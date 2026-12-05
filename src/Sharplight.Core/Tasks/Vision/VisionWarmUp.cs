namespace Sharplight.Vision;

/// <summary>
/// The input of the vision clients' <see cref="Tasks.ITaskClient.PrepareAsync"/> (#1522): a small uniform grey image. Clients whose graphs take a fixed input
/// size resize it to that size like any request, so the warm-up runs exactly the graphs a request runs; clients that compile per input size prepare
/// their default size instead (documented per client).
/// </summary>
internal static class VisionWarmUp
{
    /// <summary>Side of <see cref="Image"/>'s default square.</summary>
    internal const int DefaultSide = 64;

    /// <summary>A uniform mid-grey image of the given size (the caller's memory: disposing it does nothing).</summary>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    internal static RgbImage Image(int width = DefaultSide, int height = DefaultSide)
    {
        var rgb = new byte[3 * width * height];
        Array.Fill(rgb, (byte)128);
        return new RgbImage(width, height, rgb);
    }
}
