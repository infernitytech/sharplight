using System.Globalization;
using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>
/// Hunyuan3D's <c>ImageProcessorV2</c>: crop the object to its alpha's bounding box, scale it (OpenCV's <c>INTER_AREA</c>) so its longer side fills the
/// foreground ratio of a square with the input's longer side, centre it on white, and resize to the processor's size (OpenCV's <c>INTER_CUBIC</c>). In 8 bits.
/// </summary>
internal static class ShapeImagePreparation
{
    private const int CubicBits = 11;

    /// <summary>Cuts the object out and frames it.</summary>
    /// <param name="image">The image.</param>
    /// <param name="alpha">The object's matte, or <see langword="null"/> to find the background with <see cref="TriplaneImagePreparation.ForegroundMask"/>.</param>
    /// <param name="removeBackground">Whether to cut the object out; when false the whole image is framed and <paramref name="alpha"/> is ignored.</param>
    /// <param name="ratio">The object's share of the framed image.</param>
    /// <param name="size">The side of the result.</param>
    public static ImageInput Prepare(ImageInput image, byte[]? alpha, bool removeBackground, float ratio, int size)
    {
        byte[]? matte = null;
        if (removeBackground)
        {
            matte = alpha ?? Array.ConvertAll(TriplaneImagePreparation.ForegroundMask(image) ?? [], f => f ? (byte)255 : (byte)0);
        }

        if (matte is null || !matte.AsSpan().ContainsAnyExcept((byte)0))
        {
            matte = new byte[image.Width * image.Height];
            Array.Fill(matte, (byte)255);
        }

        return Resize(Frame(image, matte, ratio), size);
    }

    /// <summary><c>ImageProcessorV2.recenter</c>: the framed object on white, a square with the input's longer side.</summary>
    /// <param name="image">The image.</param>
    /// <param name="alpha">The matte; at least one entry is nonzero.</param>
    /// <param name="ratio">The object's share of the framed image (1 − <c>border_ratio</c>).</param>
    public static ImageInput Frame(ImageInput image, byte[] alpha, float ratio)
    {
        int w = image.Width;
        int size = Math.Max(w, image.Height);
        int x1 = int.MaxValue;
        int x2 = -1;
        int y1 = int.MaxValue;
        int y2 = -1;
        for (int p = 0; p < alpha.Length; p++)
        {
            if (alpha[p] != 0)
            {
                x1 = Math.Min(x1, p % w);
                x2 = Math.Max(x2, p % w);
                y1 = Math.Min(y1, p / w);
                y2 = Math.Max(y2, p / w);
            }
        }

        // numpy's slice leaves the last row and column out.
        int cw = Math.Max(1, x2 - x1);
        int ch = Math.Max(1, y2 - y1);
        double share = double.Parse(ratio.ToString("R", CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        int desired = (int)(size * share);
        double scale = (double)desired / Math.Max(cw, ch);
        int tw = Math.Max(1, (int)(cw * scale));
        int th = Math.Max(1, (int)(ch * scale));
        var crop = new byte[4 * cw * ch];
        var rgb = image.Rgb.Span;
        for (int y = 0; y < ch; y++)
        {
            for (int x = 0; x < cw; x++)
            {
                int p = ((y1 + y) * w) + x1 + x;
                int o = 4 * ((y * cw) + x);
                crop[o] = rgb[3 * p];
                crop[o + 1] = rgb[(3 * p) + 1];
                crop[o + 2] = rgb[(3 * p) + 2];
                crop[o + 3] = alpha[p];
            }
        }

        var scaled = ResizeArea(crop, cw, ch, tw, th);
        var output = new byte[3 * size * size];
        Array.Fill(output, (byte)255);
        int left = (size - tw) / 2;
        int top = (size - th) / 2;
        for (int y = 0; y < th; y++)
        {
            for (int x = 0; x < tw; x++)
            {
                int i = 4 * ((y * tw) + x);
                int o = 3 * (((top + y) * size) + left + x);
                float a = scaled[i + 3] / 255f;
                for (int c = 0; c < 3; c++)
                {
                    output[o + c] = (byte)Math.Clamp((scaled[i + c] * a) + (255f * (1f - a)), 0f, 255f);
                }
            }
        }

        return new ImageInput(size, size, output);
    }

    /// <summary>OpenCV's <c>INTER_CUBIC</c> (a = −0.75, no antialiasing) to a square, in its 8-bit fixed-point arithmetic.</summary>
    /// <param name="image">The image.</param>
    /// <param name="size">The side of the result.</param>
    public static ImageInput Resize(ImageInput image, int size)
    {
        if (image.Width == size && image.Height == size)
        {
            return image;
        }

        var (xs, xw) = Cubic(image.Width, size);
        var (ys, yw) = Cubic(image.Height, size);
        var rows = new int[3 * size * image.Height];
        var source = image.Rgb.AsArray();
        Parallel.For(0, image.Height, y =>
        {
            for (int x = 0; x < size; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    int sum = 0;
                    for (int t = 0; t < 4; t++)
                    {
                        int sx = Math.Clamp(xs[x] + t, 0, image.Width - 1);
                        sum += source[(3 * ((y * image.Width) + sx)) + c] * xw[(4 * x) + t];
                    }

                    rows[(3 * ((y * size) + x)) + c] = sum;
                }
            }
        });
        var output = new byte[3 * size * size];
        Parallel.For(0, size, y =>
        {
            for (int i = 0; i < 3 * size; i++)
            {
                long sum = 0;
                for (int t = 0; t < 4; t++)
                {
                    int sy = Math.Clamp(ys[y] + t, 0, image.Height - 1);
                    sum += (long)rows[(sy * 3 * size) + i] * yw[(4 * y) + t];
                }

                output[(y * 3 * size) + i] = (byte)Math.Clamp((sum + (1L << ((2 * CubicBits) - 1))) >> (2 * CubicBits), 0, 255);
            }
        });
        return new ImageInput(size, size, output);
    }

    private static (int[] Start, int[] Weights) Cubic(int source, int target)
    {
        const float A = -0.75f;
        var start = new int[target];
        var weights = new int[4 * target];
        double scale = (double)source / target;
        for (int i = 0; i < target; i++)
        {
            float f = (float)(((i + 0.5) * scale) - 0.5);
            int s = (int)MathF.Floor(f);
            f -= s;
            start[i] = s - 1;
            float w0 = ((((A * (f + 1f)) - (5f * A)) * (f + 1f)) + (8f * A)) * (f + 1f) - (4f * A);
            float w1 = ((((A + 2f) * f) - (A + 3f)) * f * f) + 1f;
            float w2 = ((((A + 2f) * (1f - f)) - (A + 3f)) * (1f - f) * (1f - f)) + 1f;
            float w3 = 1f - w0 - w1 - w2;
            weights[4 * i] = Fixed(w0);
            weights[(4 * i) + 1] = Fixed(w1);
            weights[(4 * i) + 2] = Fixed(w2);
            weights[(4 * i) + 3] = Fixed(w3);
        }

        return (start, weights);
    }

    private static int Fixed(float w) => (int)MathF.Round(w * (1 << CubicBits), MidpointRounding.ToEven);

    /// <summary>OpenCV's <c>INTER_AREA</c> of RGBA bytes: area averages when shrinking in both directions, its bilinear variant otherwise.</summary>
    internal static byte[] ResizeArea(byte[] source, int sw, int sh, int tw, int th)
    {
        if (sw == tw && sh == th)
        {
            return source;
        }

        bool area = tw <= sw && th <= sh;
        var columns = area ? AreaWeights(sw, tw) : LinearWeights(sw, tw);
        var rows = area ? AreaWeights(sh, th) : LinearWeights(sh, th);
        var output = new byte[4 * tw * th];
        Parallel.For(0, th, y =>
        {
            Span<double> sums = stackalloc double[4];
            for (int x = 0; x < tw; x++)
            {
                sums.Clear();
                foreach (var (sy, wy) in rows[y])
                {
                    foreach (var (sx, wx) in columns[x])
                    {
                        int i = 4 * ((sy * sw) + sx);
                        for (int c = 0; c < 4; c++)
                        {
                            sums[c] += source[i + c] * wy * wx;
                        }
                    }
                }

                for (int c = 0; c < 4; c++)
                {
                    output[(4 * ((y * tw) + x)) + c] = (byte)Math.Clamp(Math.Round(sums[c], MidpointRounding.ToEven), 0, 255);
                }
            }
        });
        return output;
    }

    private static (int Source, double Weight)[][] AreaWeights(int source, int target)
    {
        double scale = (double)source / target;
        var result = new (int, double)[target][];
        for (int i = 0; i < target; i++)
        {
            double from = i * scale;
            double to = Math.Min(from + scale, source);
            var taps = new List<(int, double)>();
            for (int s = (int)from; s < source && s < to; s++)
            {
                double covered = Math.Min(to, s + 1) - Math.Max(from, s);
                if (covered > 1e-9)
                {
                    taps.Add((s, covered / (to - from)));
                }
            }

            result[i] = [.. taps];
        }

        return result;
    }

    // cv::resize with INTER_AREA when enlarging: a bilinear blend only where a target pixel straddles two source pixels.
    private static (int Source, double Weight)[][] LinearWeights(int source, int target)
    {
        double scale = (double)source / target;
        double inverse = (double)target / source;
        var result = new (int, double)[target][];
        for (int i = 0; i < target; i++)
        {
            int s = (int)Math.Floor(i * scale);
            double f = (i + 1) - ((s + 1) * inverse);
            f = f <= 0 ? 0 : f - Math.Floor(f);
            s = Math.Clamp(s, 0, source - 1);
            int next = Math.Min(s + 1, source - 1);
            result[i] = [(s, 1 - f), (next, f)];
        }

        return result;
    }
}
