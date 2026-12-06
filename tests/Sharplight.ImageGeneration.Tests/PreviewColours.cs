using Sharplight.Imaging;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Compares a video run's last step previews (one image per latent frame) with its decoded frames box-filtered to the preview size
/// (#836, #1010): PSNR and the largest per-channel mean error (the tint a viewer sees), optionally writing both as PNGs.
/// </summary>
internal static class PreviewColours
{
    /// <summary>The worst PSNR and channel-mean error over the latent frames, and the mean of the per-frame PSNRs.</summary>
    public readonly record struct Result(double WorstPsnr, double MeanPsnr, double WorstMeanError);

    /// <summary>
    /// Compares every preview frame with the decoded frames its latent frame covers (the first latent frame holds frame 0, latent frame
    /// k ≥ 1 frames t (k − 1) + 1 .. t k with the temporal factor t = (frames − 1) / (latent frames − 1)), averaged and box-filtered; writes
    /// <c>{name}-preview-NN.png</c> / <c>{name}-decoded-NN.png</c> into <paramref name="output"/> when it is not empty.
    /// </summary>
    public static Result Compare(IReadOnlyList<RgbImage> previews, IReadOnlyList<RgbImage> frames, string name, string output)
    {
        int temporal = previews.Count > 1 ? (frames.Count - 1) / (previews.Count - 1) : 1;
        double worst = double.MaxValue, sum = 0, worstMean = 0;
        for (int k = 0; k < previews.Count; k++)
        {
            int first = k == 0 ? 0 : temporal * (k - 1) + 1;
            int last = Math.Min(k == 0 ? 0 : temporal * k, frames.Count - 1);
            var small = Average([.. Enumerable.Range(first, last - first + 1).Select(i => BoxDownscale(frames[i], previews[k].Width, previews[k].Height))]);
            byte[] rgb = previews[k].Rgb.AsArray();
            byte[] reference = small.Rgb.AsArray();
            double psnr = Env.Psnr(rgb, reference);
            double meanError = Enumerable.Range(0, 3).Max(c => Math.Abs(ChannelMean(rgb, c) - ChannelMean(reference, c)));
            worst = Math.Min(worst, psnr);
            sum += psnr;
            worstMean = Math.Max(worstMean, meanError);
            if (output.Length > 0)
            {
                Directory.CreateDirectory(output);
                File.WriteAllBytes(Path.Combine(output, $"{name}-preview-{k:D2}.png"), PngCodec.Encode(previews[k]).ToArray());
                File.WriteAllBytes(Path.Combine(output, $"{name}-decoded-{k:D2}.png"), PngCodec.Encode(small).ToArray());
            }
        }

        return new Result(worst, sum / previews.Count, worstMean);
    }

    /// <summary>The mean of one channel of interleaved RGB bytes, 0..255.</summary>
    public static double ChannelMean(byte[] rgb, int channel)
    {
        double sum = 0;
        for (int i = channel; i < rgb.Length; i += 3)
        {
            sum += rgb[i];
        }

        return sum / (rgb.Length / 3);
    }

    /// <summary>An RGB image box-filtered down by whole factors.</summary>
    public static RgbImage BoxDownscale(RgbImage image, int width, int height)
    {
        int fx = image.Width / width, fy = image.Height / height;
        byte[] source = image.Rgb.AsArray();
        var target = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < 3; c++)
                {
                    int sum = 0;
                    for (int dy = 0; dy < fy; dy++)
                    {
                        for (int dx = 0; dx < fx; dx++)
                        {
                            sum += source[((y * fy + dy) * image.Width + x * fx + dx) * 3 + c];
                        }
                    }

                    target[(y * width + x) * 3 + c] = (byte)((sum + fx * fy / 2) / (fx * fy));
                }
            }
        }

        return new RgbImage(width, height, target);
    }

    private static RgbImage Average(RgbImage[] images)
    {
        if (images.Length == 1)
        {
            return images[0];
        }

        var target = new byte[images[0].Rgb.Length];
        for (int i = 0; i < target.Length; i++)
        {
            int sum = 0;
            foreach (var image in images)
            {
                sum += image.Rgb.Span[i];
            }

            target[i] = (byte)((sum + images.Length / 2) / images.Length);
        }

        return new RgbImage(images[0].Width, images[0].Height, target);
    }
}
