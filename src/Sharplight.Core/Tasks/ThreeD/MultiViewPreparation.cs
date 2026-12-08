using Sharplight.Vision;

namespace Sharplight.ThreeD;

/// <summary>
/// The views of a multi-view request fitted to the network as VGGT's <c>load_and_preprocess_images</c> does it: Pillow's bicubic resize to the side (width, or the
/// longer side with <see cref="ViewFit.Pad"/>) with the other side rounded to a multiple of the patch size, a centre crop to the side (crop) or white padding
/// to a square (pad), and views of different sizes padded with white to the largest.
/// </summary>
internal static class MultiViewPreparation
{
    private static readonly float[] s_mean = ImageNormalization.ImageNetMean;
    private static readonly float[] s_std = ImageNormalization.ImageNetStd;

    /// <summary>The prepared views (8-bit RGB) and their common size.</summary>
    /// <param name="views">The input views.</param>
    /// <param name="fit">Crop or pad.</param>
    /// <param name="side">The network's side (518).</param>
    /// <param name="patch">The patch size (14).</param>
    public static (byte[][] Rgb, int Width, int Height) Prepare(IReadOnlyList<RgbImage> views, ViewFit fit, int side, int patch)
    {
        var (rgb, width, height, _) = PrepareWithFrames(views, fit, side, patch);
        return (rgb, width, height);
    }

    /// <summary>Like <see cref="Prepare"/>, also giving each view's mapping between its input image and the prepared view.</summary>
    /// <param name="views">The input views.</param>
    /// <param name="fit">Crop or pad.</param>
    /// <param name="side">The network's side (518).</param>
    /// <param name="patch">The patch size (14).</param>
    public static (byte[][] Rgb, int Width, int Height, ViewFrame[] Frames) PrepareWithFrames(IReadOnlyList<RgbImage> views, ViewFit fit, int side, int patch)
    {
        var fitted = new (byte[] Rgb, int Width, int Height, ViewFrame Frame)[views.Count];
        for (int i = 0; i < views.Count; i++)
        {
            fitted[i] = Fit(views[i], fit, side, patch);
        }

        int width = fitted.Max(v => v.Width);
        int height = fitted.Max(v => v.Height);
        var rgb = new byte[views.Count][];
        var frames = new ViewFrame[views.Count];
        for (int i = 0; i < views.Count; i++)
        {
            rgb[i] = Pad(fitted[i].Rgb, fitted[i].Width, fitted[i].Height, width, height);
            frames[i] = fitted[i].Frame.Shifted((width - fitted[i].Width) / 2, (height - fitted[i].Height) / 2);
        }

        return (rgb, width, height, frames);
    }

    /// <summary>The network input of prepared views: per view the patches row-major, each (channel, row, column), (x / 255 − mean) / std.</summary>
    /// <param name="views">The prepared views.</param>
    /// <param name="width">Their width.</param>
    /// <param name="height">Their height.</param>
    /// <param name="patch">The patch size.</param>
    public static float[] Patches(byte[][] views, int width, int height, int patch)
    {
        int gw = width / patch;
        int gh = height / patch;
        int row = 3 * patch * patch;
        var patches = new float[(long)views.Length * gh * gw * row];
        Parallel.For(0, views.Length * gh, vy =>
        {
            int v = vy / gh;
            int py = vy % gh;
            var rgb = views[v];
            for (int px = 0; px < gw; px++)
            {
                long offset = ((((long)v * gh) + py) * gw + px) * row;
                for (int c = 0; c < 3; c++)
                {
                    for (int ky = 0; ky < patch; ky++)
                    {
                        int y = (py * patch) + ky;
                        for (int kx = 0; kx < patch; kx++)
                        {
                            int x = (px * patch) + kx;
                            float value = rgb[(((y * width) + x) * 3) + c] / 255f;
                            patches[offset + (((c * patch) + ky) * patch) + kx] = (value - s_mean[c]) / s_std[c];
                        }
                    }
                }
            }
        });
        return patches;
    }

    private static (byte[] Rgb, int Width, int Height, ViewFrame Frame) Fit(RgbImage image, ViewFit fit, int side, int patch)
    {
        int w = image.Width;
        int h = image.Height;
        int nw;
        int nh;
        if (fit == ViewFit.Pad && h > w)
        {
            nh = side;
            nw = Math.Max(patch, (int)Math.Round(w * ((double)nh / h) / patch, MidpointRounding.ToEven) * patch);
        }
        else
        {
            nw = side;
            nh = Math.Max(patch, (int)Math.Round(h * ((double)nw / w) / patch, MidpointRounding.ToEven) * patch);
        }

        var rgb = nw == w && nh == h ? image.Rgb.AsArray() : VisionPreprocessor.Resize(image.Rgb.AsArray(), w, h, nw, nh, ImageResampleFilter.Bicubic, ImageResizeReference.Pillow);
        var frame = new ViewFrame((float)nw / w, (float)nh / h, 0, 0);
        if (fit == ViewFit.Crop && nh > side)
        {
            int top = (nh - side) / 2;
            var cropped = new byte[3 * nw * side];
            Array.Copy(rgb, 3L * top * nw, cropped, 0, cropped.Length);
            return (cropped, nw, side, frame.Shifted(0, -top));
        }

        return fit == ViewFit.Pad ? (Pad(rgb, nw, nh, side, side), side, side, frame.Shifted((side - nw) / 2, (side - nh) / 2)) : (rgb, nw, nh, frame);
    }

    // White padding around the centre (torch.nn.functional.pad with value 1.0; the top / left get the smaller half).
    private static byte[] Pad(byte[] rgb, int width, int height, int toWidth, int toHeight)
    {
        if (width == toWidth && height == toHeight)
        {
            return rgb;
        }

        int top = (toHeight - height) / 2;
        int left = (toWidth - width) / 2;
        var padded = new byte[3 * toWidth * toHeight];
        Array.Fill(padded, (byte)255);
        for (int y = 0; y < height; y++)
        {
            Array.Copy(rgb, 3L * y * width, padded, 3L * (((top + y) * toWidth) + left), 3L * width);
        }

        return padded;
    }
}
