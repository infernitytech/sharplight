using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The camera preprocessing of LeRobot's pi0 (<c>PI0Policy._preprocess_images</c>, openpi's <c>resize_with_pad_torch</c>): the 8-bit image as float32 in
/// [0, 1], resized without distortion to fit the square side (<c>F.interpolate</c> bilinear, <c>align_corners=False</c>, no antialiasing, clamped to
/// [0, 1]) and padded with black, centered; then mapped to [−1, 1]. An image of the square size is only mapped.
/// </summary>
internal static class Pi0ImagePreprocessing
{
    /// <summary>The planes [3, side, side] in [−1, 1].</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="side">The model's square image side.</param>
    public static float[] Planes(RgbImage image, int side)
    {
        int w = image.Width;
        int h = image.Height;
        var rgb = image.Rgb.Span;
        var planes = new float[3 * side * side];
        if (w == side && h == side)
        {
            for (int c = 0; c < 3; c++)
            {
                for (int i = 0; i < side * side; i++)
                {
                    planes[(c * side * side) + i] = (rgb[(i * 3) + c] / 255f * 2f) - 1f;
                }
            }

            return planes;
        }

        // Python's arithmetic: ratio = max(w / side, h / side), sizes int(dimension / ratio).
        double ratio = Math.Max((double)w / side, (double)h / side);
        int rh = (int)(h / ratio);
        int rw = (int)(w / ratio);
        int padTop = (side - rh) / 2;
        int padLeft = (side - rw) / 2;
        planes.AsSpan().Fill(-1f);
        float scaleY = (float)h / rh;
        float scaleX = (float)w / rw;
        var x0 = new int[rw];
        var x1 = new int[rw];
        var lx = new float[rw];
        for (int x = 0; x < rw; x++)
        {
            Source(scaleX, x, w, out x0[x], out x1[x], out lx[x]);
        }

        for (int y = 0; y < rh; y++)
        {
            Source(scaleY, y, h, out int y0, out int y1, out float ly);
            float hy0 = 1f - ly;
            for (int x = 0; x < rw; x++)
            {
                float wx0 = 1f - lx[x];
                for (int c = 0; c < 3; c++)
                {
                    float v00 = rgb[(((y0 * w) + x0[x]) * 3) + c] / 255f;
                    float v01 = rgb[(((y0 * w) + x1[x]) * 3) + c] / 255f;
                    float v10 = rgb[(((y1 * w) + x0[x]) * 3) + c] / 255f;
                    float v11 = rgb[(((y1 * w) + x1[x]) * 3) + c] / 255f;
                    float v = (hy0 * ((wx0 * v00) + (lx[x] * v01))) + (ly * ((wx0 * v10) + (lx[x] * v11)));
                    planes[(c * side * side) + ((padTop + y) * side) + padLeft + x] = (Math.Clamp(v, 0f, 1f) * 2f) - 1f;
                }
            }
        }

        return planes;
    }

    // PyTorch's area_pixel_compute_source_index for align_corners=False (negative sources clamp to 0) and the neighbour / weight it reads.
    private static void Source(float scale, int destination, int size, out int i0, out int i1, out float lambda)
    {
        float src = Math.Max((scale * (destination + 0.5f)) - 0.5f, 0f);
        i0 = Math.Min((int)src, size - 1);
        i1 = i0 < size - 1 ? i0 + 1 : i0;
        lambda = src - i0;
    }
}
