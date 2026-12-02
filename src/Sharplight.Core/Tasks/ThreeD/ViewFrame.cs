using System.Numerics;

namespace Sharplight.ThreeD;

/// <summary>
/// Where an input image's pixels land in its prepared view (<see cref="MultiViewPreparation"/>): a resize by <see cref="ScaleX"/> / <see cref="ScaleY"/> (pixel
/// centres at half-integers of the image's extent, as Pillow resamples), then a shift by <see cref="OffsetX"/> / <see cref="OffsetY"/> (crop, padding).
/// Coordinates are pixel positions with the first pixel's centre at (0, 0).
/// </summary>
/// <param name="ScaleX">Prepared pixels per input pixel, horizontally.</param>
/// <param name="ScaleY">Prepared pixels per input pixel, vertically.</param>
/// <param name="OffsetX">The shift after the resize, horizontally.</param>
/// <param name="OffsetY">The shift after the resize, vertically.</param>
internal readonly record struct ViewFrame(float ScaleX, float ScaleY, float OffsetX, float OffsetY)
{
    /// <summary>The frame of a view that is its own input (no resize or shift).</summary>
    public static ViewFrame Identity => new(1, 1, 0, 0);

    /// <summary>This frame followed by a shift.</summary>
    public ViewFrame Shifted(float x, float y) => this with { OffsetX = OffsetX + x, OffsetY = OffsetY + y };

    /// <summary>An input image position in the prepared view.</summary>
    public Vector2 ToPrepared(Vector2 image)
        => new((((image.X + 0.5f) * ScaleX) - 0.5f) + OffsetX, (((image.Y + 0.5f) * ScaleY) - 0.5f) + OffsetY);

    /// <summary>A prepared view position in the input image.</summary>
    public Vector2 ToImage(Vector2 prepared)
        => new(((prepared.X - OffsetX + 0.5f) / ScaleX) - 0.5f, ((prepared.Y - OffsetY + 0.5f) / ScaleY) - 0.5f);
}
