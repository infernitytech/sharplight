using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Models;

namespace Sharplight.Vision;

/// <summary>
/// The aspect-preserving input size of segmenters whose graphs are built for a fixed square but rebuilt per input size (#1863, Mask2Former / OneFormer on Swin):
/// the vision encoder's component config <see cref="Key"/> holds the processor's shortest and longest edge, and the adapter rebuilds its graphs for the adapter
/// dimensions <see cref="HeightDimension"/> / <see cref="WidthDimension"/> (<see cref="Tasks.TaskModel.DefinitionFor"/>).
/// </summary>
/// <param name="ShortestEdge">The shorter side's target.</param>
/// <param name="LongestEdge">The cap of the longer side, or 0 for none.</param>
internal sealed record AspectResize(int ShortestEdge, int LongestEdge)
{
    /// <summary>The vision encoder component config key: an object with <c>shortestEdge</c> and <c>longestEdge</c>.</summary>
    public const string Key = "aspectResize";

    /// <summary>The adapter dimension of the input height.</summary>
    public const string HeightDimension = "height";

    /// <summary>The adapter dimension of the input width.</summary>
    public const string WidthDimension = "width";

    /// <summary>The resize of a component's config, or null when it has none.</summary>
    /// <param name="component">The vision encoder component.</param>
    public static AspectResize? Of(ModelComponent component)
        => component.Config.TryGetValue(Key, out var value) && value.ValueKind == JsonValueKind.Object && value.Int("shortestEdge", 0) > 0
            ? new AspectResize(value.Int("shortestEdge", 0), value.Int("longestEdge", 0))
            : null;

    /// <summary>
    /// The resized (height, width) of an image, as transformers' <c>get_size_with_aspect_ratio</c> computes it: the shorter side becomes
    /// <see cref="ShortestEdge"/> unless the longer one would exceed <see cref="LongestEdge"/>, the longer side is truncated.
    /// </summary>
    /// <param name="height">The image height.</param>
    /// <param name="width">The image width.</param>
    public (int Height, int Width) OutputSize(int height, int width)
    {
        int size = ShortestEdge;
        double? raw = null;
        if (LongestEdge > 0)
        {
            double min = Math.Min(height, width);
            double max = Math.Max(height, width);
            if (max / min * size > LongestEdge)
            {
                raw = LongestEdge * min / max;
                size = (int)Math.Round(raw.Value, MidpointRounding.ToEven);
            }
        }

        if ((height <= width && height == size) || (width <= height && width == size))
        {
            return (height, width);
        }

        return width < height
            ? ((int)((raw ?? size) * height / width), size)
            : (size, (int)((raw ?? size) * width / height));
    }

    /// <summary>A processor that resizes exactly to <paramref name="height"/> x <paramref name="width"/> with the other settings of <paramref name="config"/>.</summary>
    /// <param name="config">The model's processor configuration.</param>
    /// <param name="height">The input height.</param>
    /// <param name="width">The input width.</param>
    public static ImageProcessor Processor(ImageProcessorConfig config, int height, int width)
        => new(config with { ResizeMode = ImageResizeMode.Exact, Width = width, Height = height, CropWidth = 0, CropHeight = 0 });

    /// <summary>The adapter dimensions of an input size.</summary>
    /// <param name="height">The input height.</param>
    /// <param name="width">The input width.</param>
    public static IReadOnlyDictionary<string, long> Dimensions(int height, int width)
        => new Dictionary<string, long>(StringComparer.Ordinal) { [HeightDimension] = height, [WidthDimension] = width };
}
