using Sharplight.Vision;

namespace Sharplight.Studio.Services.Imaging;

/// <summary>Draws labelled boxes into a copy of an RGB image (no imaging library: the pixels are written directly, with a small bitmap font).</summary>
internal sealed class ImageAnnotator
{
    private static readonly (byte R, byte G, byte B)[] s_palette =
    [
        (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195),
    ];

    private readonly byte[] _rgb;
    private readonly int _width;
    private readonly int _height;

    /// <summary>Starts from a copy of <paramref name="image"/>.</summary>
    /// <param name="image">The image to draw on.</param>
    public ImageAnnotator(ImageInput image)
    {
        ArgumentNullException.ThrowIfNull(image);
        _width = image.Width;
        _height = image.Height;
        _rgb = image.Rgb.ToArray();
    }

    /// <summary>The color of a class, as 0xRRGGBB (the legend of the page uses the same).</summary>
    /// <param name="colorIndex">The class index.</param>
    public static uint ColorOf(int colorIndex)
    {
        var color = s_palette[Math.Abs(colorIndex) % s_palette.Length];
        return (uint)(color.R << 16 | color.G << 8 | color.B);
    }

    /// <summary>Draws a box in the color of <paramref name="colorIndex"/> with a label on a filled strip above it (the line width and the text grow with the image).</summary>
    /// <param name="box">The box in image pixels.</param>
    /// <param name="colorIndex">Selects the color (typically the class index).</param>
    /// <param name="label">The text (letters, digits and common punctuation; other characters are skipped).</param>
    public void DrawBox(BoundingBox box, int colorIndex, string label)
    {
        var color = s_palette[Math.Abs(colorIndex) % s_palette.Length];
        int x1 = (int)MathF.Round(box.X1);
        int y1 = (int)MathF.Round(box.Y1);
        int x2 = (int)MathF.Round(box.X2);
        int y2 = (int)MathF.Round(box.Y2);
        int scale = Math.Max(1, Math.Max(_width, _height) / 480);
        int line = Math.Max(2, scale + 1);
        for (int t = 0; t < line; t++)
        {
            FillRectangle(x1, y1 + t, x2, y1 + t + 1, color);
            FillRectangle(x1, y2 - t - 1, x2, y2 - t, color);
            FillRectangle(x1 + t, y1, x1 + t + 1, y2, color);
            FillRectangle(x2 - t - 1, y1, x2 - t, y2, color);
        }

        int textWidth = label.Length * 6 * scale;
        int top = Math.Max(0, y1 - 9 * scale);
        FillRectangle(x1, top, x1 + textWidth + 2, top + 9 * scale, color);
        DrawText(x1 + 2, top + scale, label, scale, (0, 0, 0));
    }

    /// <summary>Tints the pixels of an object mask in the color of <paramref name="colorIndex"/> (draw masks before boxes, so the labels stay readable).</summary>
    /// <param name="mask">The mask, at the size of the image.</param>
    /// <param name="colorIndex">Selects the color (typically the class index).</param>
    public void FillMask(SegmentMask mask, int colorIndex)
    {
        ArgumentNullException.ThrowIfNull(mask);
        if (mask.Width != _width || mask.Height != _height)
        {
            return;
        }

        const float Opacity = 0.45f;
        var color = s_palette[Math.Abs(colorIndex) % s_palette.Length];
        var pixels = mask.Pixels.Span;
        for (int i = 0; i < pixels.Length; i++)
        {
            if (pixels[i])
            {
                _rgb[3 * i] = (byte)((_rgb[3 * i] * (1 - Opacity)) + (color.R * Opacity) + 0.5f);
                _rgb[(3 * i) + 1] = (byte)((_rgb[(3 * i) + 1] * (1 - Opacity)) + (color.G * Opacity) + 0.5f);
                _rgb[(3 * i) + 2] = (byte)((_rgb[(3 * i) + 2] * (1 - Opacity)) + (color.B * Opacity) + 0.5f);
            }
        }
    }

    /// <summary>The annotated image.</summary>
    public ImageInput ToImage() => new(_width, _height, (byte[])_rgb.Clone());

    private void FillRectangle(int x1, int y1, int x2, int y2, (byte R, byte G, byte B) color)
    {
        for (int y = Math.Max(0, y1); y < Math.Min(_height, y2); y++)
        {
            for (int x = Math.Max(0, x1); x < Math.Min(_width, x2); x++)
            {
                int i = 3 * (y * _width + x);
                _rgb[i] = color.R;
                _rgb[i + 1] = color.G;
                _rgb[i + 2] = color.B;
            }
        }
    }

    private void DrawText(int x, int y, string text, int scale, (byte R, byte G, byte B) color)
    {
        foreach (char c in text.ToUpperInvariant())
        {
            if (TinyFont.Glyph(c) is { } rows)
            {
                for (int row = 0; row < 7; row++)
                {
                    for (int col = 0; col < 5; col++)
                    {
                        if ((rows[row] >> (4 - col) & 1) != 0)
                        {
                            FillRectangle(x + col * scale, y + row * scale, x + (col + 1) * scale, y + (row + 1) * scale, color);
                        }
                    }
                }
            }

            x += 6 * scale;
        }
    }
}
