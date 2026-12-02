using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>
/// TripoSR's input preparation: the object's cut-out (the request's alpha matte, e.g. from BiRefNet / RMBG run by the caller, else the fallback heuristic: the
/// background is what connects to the image border in a colour close to the border's typical colour), the crop to the foreground padded to a square whose
/// side is the foreground's divided by the foreground ratio, composited on 50 % gray in 8 bits as TripoSR's <c>run.py</c> does; then PyTorch's antialiased
/// bilinear resize to the network's input, ImageNet normalization and patches.
/// </summary>
internal static class TriplaneImagePreparation
{
    private static readonly float[] s_mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] s_std = [0.229f, 0.224f, 0.225f];

    /// <summary>The largest squared RGB distance to the border colour that still counts as background.</summary>
    private const int BackgroundTolerance = 3 * 24 * 24;

    /// <summary>Removes the background (when asked) and frames the foreground on gray.</summary>
    /// <param name="image">The image.</param>
    /// <param name="alpha">The object's alpha matte (one byte per pixel), or <see langword="null"/> to find the background with <see cref="ForegroundMask"/>.</param>
    /// <param name="removeBackground">Whether to replace the background; when false the image is returned as it is and <paramref name="alpha"/> is ignored.</param>
    /// <param name="ratio">The foreground's share of the prepared image's side.</param>
    /// <returns>The prepared image (the input itself when nothing is removed or no foreground is found).</returns>
    public static ImageInput Prepare(ImageInput image, byte[]? alpha, bool removeBackground, float ratio)
    {
        if (!removeBackground)
        {
            return image;
        }

        if (alpha is not null)
        {
            if (alpha.Length != image.Width * image.Height)
            {
                throw new ArgumentException($"The foreground alpha has {alpha.Length} entries; the {image.Width}x{image.Height} image needs {image.Width * image.Height}.",
                    nameof(alpha));
            }

            return alpha.AsSpan().ContainsAnyExcept((byte)0) ? Frame(image, alpha, ratio) : image;
        }

        var foreground = ForegroundMask(image);
        return foreground is null ? image : Frame(image, foreground, ratio);
    }

    /// <summary>
    /// The foreground mask: pixels not reachable from the border through pixels within the tolerance of the border's median colour. Null when the
    /// border has no common colour (more than half of it far from the median) or nothing is left.
    /// </summary>
    /// <param name="image">The image.</param>
    public static bool[]? ForegroundMask(ImageInput image)
    {
        int w = image.Width;
        int h = image.Height;
        var rgb = image.Rgb.AsArray();
        var border = new List<int>();
        for (int x = 0; x < w; x++)
        {
            border.Add(x);
            border.Add(((h - 1) * w) + x);
        }

        for (int y = 1; y < h - 1; y++)
        {
            border.Add(y * w);
            border.Add((y * w) + w - 1);
        }

        int Median(int channel)
        {
            var values = border.Select(p => (int)rgb[(3 * p) + channel]).Order().ToList();
            return values[values.Count / 2];
        }

        int mr = Median(0);
        int mg = Median(1);
        int mb = Median(2);
        bool Near(int p)
        {
            int dr = rgb[3 * p] - mr;
            int dg = rgb[(3 * p) + 1] - mg;
            int db = rgb[(3 * p) + 2] - mb;
            return (dr * dr) + (dg * dg) + (db * db) <= BackgroundTolerance;
        }

        if (border.Count(Near) * 2 < border.Count)
        {
            return null;
        }

        var background = new bool[w * h];
        var queue = new Queue<int>();
        foreach (int p in border)
        {
            if (!background[p] && Near(p))
            {
                background[p] = true;
                queue.Enqueue(p);
            }
        }

        while (queue.Count > 0)
        {
            int p = queue.Dequeue();
            int x = p % w;
            int y = p / w;
            void Visit(int q)
            {
                if (!background[q] && Near(q))
                {
                    background[q] = true;
                    queue.Enqueue(q);
                }
            }

            if (x > 0)
            {
                Visit(p - 1);
            }

            if (x < w - 1)
            {
                Visit(p + 1);
            }

            if (y > 0)
            {
                Visit(p - w);
            }

            if (y < h - 1)
            {
                Visit(p + w);
            }
        }

        var foreground = new bool[w * h];
        bool any = false;
        for (int p = 0; p < foreground.Length; p++)
        {
            foreground[p] = !background[p];
            any |= foreground[p];
        }

        return any ? foreground : null;
    }

    /// <summary>Frames the pixels of a binary foreground mask (see the alpha overload).</summary>
    /// <param name="image">The image.</param>
    /// <param name="foreground">The foreground mask.</param>
    /// <param name="ratio">The foreground ratio.</param>
    public static ImageInput Frame(ImageInput image, bool[] foreground, float ratio)
    {
        var alpha = new byte[foreground.Length];
        for (int p = 0; p < alpha.Length; p++)
        {
            alpha[p] = foreground[p] ? (byte)255 : (byte)0;
        }

        return Frame(image, alpha, ratio);
    }

    /// <summary>
    /// TripoSR's <c>resize_foreground</c> and gray compositing: crop to the bounding box of the pixels with nonzero alpha (as numpy slices it: the last row
    /// and column are left out), pad to a square, pad to <c>side / ratio</c>, blend onto 50 % gray by the alpha (<c>rgb · a + (1 − a) · 0.5</c>); in 8 bits
    /// with run.py's float32 arithmetic and truncation.
    /// </summary>
    /// <param name="image">The image.</param>
    /// <param name="alpha">The alpha matte, one byte per pixel; at least one is nonzero.</param>
    /// <param name="ratio">The foreground ratio.</param>
    public static ImageInput Frame(ImageInput image, byte[] alpha, float ratio)
    {
        int w = image.Width;
        int x1 = int.MaxValue;
        int x2 = -1;
        int y1 = int.MaxValue;
        int y2 = -1;
        for (int p = 0; p < alpha.Length; p++)
        {
            if (alpha[p] != 0)
            {
                int x = p % w;
                int y = p / w;
                x1 = Math.Min(x1, x);
                x2 = Math.Max(x2, x);
                y1 = Math.Min(y1, y);
                y2 = Math.Max(y2, y);
            }
        }

        int fh = Math.Max(1, y2 - y1);
        int fw = Math.Max(1, x2 - x1);
        int size = Math.Max(fh, fw);
        // Python divides by the double the user typed (0.85), not by the float nearest to it.
        double r = double.Parse(ratio.ToString("R", System.Globalization.CultureInfo.InvariantCulture), System.Globalization.CultureInfo.InvariantCulture);
        int side = Math.Max(size, (int)(size / r));
        int top = ((size - fh) / 2) + ((side - size) / 2);
        int left = ((size - fw) / 2) + ((side - size) / 2);
        byte gray = Blend(0, 0f);
        var output = new byte[3 * side * side];
        Array.Fill(output, gray);
        var source = image.Rgb.Span;
        for (int y = 0; y < fh; y++)
        {
            for (int x = 0; x < fw; x++)
            {
                int p = ((y1 + y) * w) + x1 + x;
                if (alpha[p] == 0)
                {
                    continue;
                }

                float a = alpha[p] / 255f;
                int o = 3 * (((top + y) * side) + left + x);
                for (int c = 0; c < 3; c++)
                {
                    output[o + c] = Blend(source[(3 * p) + c], a);
                }
            }
        }

        return new ImageInput(side, side, output);
    }

    // run.py: image / 255 in float32, rgb * a + (1 - a) * 0.5, then (image * 255).astype(uint8).
    internal static byte Blend(byte value, float a)
    {
        float blended = (value / 255f * a) + ((1f - a) * 0.5f);
        return (byte)(int)(blended * 255f);
    }

    /// <summary>
    /// Resizes to <paramref name="size"/>² with PyTorch's antialiased bilinear interpolation (<c>F.interpolate(mode="bilinear", align_corners=False,
    /// antialias=True)</c> on values in [0, 1]), normalizes with the ImageNet statistics and cuts <paramref name="patch"/>² patches (channel, row, column
    /// per patch, patches row by row).
    /// </summary>
    /// <param name="image">The image.</param>
    /// <param name="size">The network's input side.</param>
    /// <param name="patch">The patch side.</param>
    public static float[] Patches(ImageInput image, int size, int patch)
    {
        var planes = new float[3][];
        var rgb = image.Rgb.Span;
        for (int c = 0; c < 3; c++)
        {
            var plane = new float[image.Width * image.Height];
            for (int p = 0; p < plane.Length; p++)
            {
                plane[p] = rgb[(3 * p) + c] / 255f;
            }

            planes[c] = Resize(plane, image.Width, image.Height, size, size);
        }

        int grid = size / patch;
        int width = 3 * patch * patch;
        var patches = new float[grid * grid * width];
        for (int py = 0; py < grid; py++)
        {
            for (int px = 0; px < grid; px++)
            {
                int o = ((py * grid) + px) * width;
                for (int c = 0; c < 3; c++)
                {
                    for (int y = 0; y < patch; y++)
                    {
                        for (int x = 0; x < patch; x++)
                        {
                            float value = planes[c][(((py * patch) + y) * size) + (px * patch) + x];
                            patches[o + (((c * patch) + y) * patch) + x] = (value - s_mean[c]) / s_std[c];
                        }
                    }
                }
            }
        }

        return patches;
    }

    // Separable: along the width first, then the height (PyTorch's CPU order).
    private static float[] Resize(float[] plane, int inW, int inH, int outW, int outH)
    {
        if (inW == outW && inH == outH)
        {
            return plane;
        }

        var (xStart, xWeights, xTaps) = Weights(inW, outW);
        var (yStart, yWeights, yTaps) = Weights(inH, outH);
        var rows = new float[inH * outW];
        for (int y = 0; y < inH; y++)
        {
            for (int x = 0; x < outW; x++)
            {
                float sum = 0;
                for (int t = 0; t < xTaps; t++)
                {
                    float wt = xWeights[(x * xTaps) + t];
                    if (wt != 0)
                    {
                        sum += plane[(y * inW) + xStart[x] + t] * wt;
                    }
                }

                rows[(y * outW) + x] = sum;
            }
        }

        var output = new float[outH * outW];
        for (int y = 0; y < outH; y++)
        {
            for (int x = 0; x < outW; x++)
            {
                float sum = 0;
                for (int t = 0; t < yTaps; t++)
                {
                    float wt = yWeights[(y * yTaps) + t];
                    if (wt != 0)
                    {
                        sum += rows[((yStart[y] + t) * outW) + x] * wt;
                    }
                }

                output[(y * outW) + x] = sum;
            }
        }

        return output;
    }

    // PyTorch's _compute_indices_weights_aa for the triangle filter: support 1 (widened by the scale when shrinking), weights normalized per output.
    private static (int[] Start, float[] Weights, int Taps) Weights(int inSize, int outSize)
    {
        float scale = (float)inSize / outSize;
        float support = scale >= 1f ? scale : 1f;
        float invScale = scale >= 1f ? 1f / scale : 1f;
        int taps = (int)Math.Ceiling(support) * 2 + 1;
        var start = new int[outSize];
        var weights = new float[outSize * taps];
        for (int i = 0; i < outSize; i++)
        {
            float center = scale * (i + 0.5f);
            int xmin = Math.Max((int)(center - support + 0.5f), 0);
            int xsize = Math.Min((int)(center + support + 0.5f), inSize) - xmin;
            start[i] = xmin;
            float total = 0;
            for (int j = 0; j < xsize && j < taps; j++)
            {
                float wt = Math.Max(0f, 1f - Math.Abs((j + xmin - center + 0.5f) * invScale));
                weights[(i * taps) + j] = wt;
                total += wt;
            }

            if (total != 0)
            {
                for (int j = 0; j < taps; j++)
                {
                    weights[(i * taps) + j] /= total;
                }
            }
        }

        return (start, weights, taps);
    }
}
