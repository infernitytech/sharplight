using Sharplight.Vision;

namespace Sharplight.Studio.Services.Imaging;

/// <summary>
/// Canny edge detection on the host, as the Canny ControlNets were trained on (lllyasviel's annotator and the diffusers examples run OpenCV's
/// <c>cv2.Canny(rgb, 100, 200)</c> on the RGB image): 3x3 Sobel gradients per channel (replicated border), per pixel the channel with the
/// largest L1 magnitude, non-maximum suppression in four directions (OpenCV's fixed-point tan 22.5° test) and hysteresis with 8-connectivity.
/// Bit for bit OpenCV's result. The output is white edges on black, the control image a Canny ControlNet takes.
/// </summary>
internal static class CannyEdges
{
    /// <summary>OpenCV's and the ControlNet annotator's low threshold.</summary>
    public const int DefaultLow = 100;

    /// <summary>OpenCV's and the ControlNet annotator's high threshold.</summary>
    public const int DefaultHigh = 200;

    // tan(22.5°) in OpenCV's 15-bit fixed point.
    private const int Shift = 15;
    private const long Tan22 = 13573;

    /// <summary>The edge map of an image.</summary>
    /// <param name="image">The image.</param>
    /// <param name="low">Gradient magnitude (|gx| + |gy| on 0-255 luma) above which a pixel joins an edge that is connected to a strong one.</param>
    /// <param name="high">Gradient magnitude above which a pixel starts an edge.</param>
    /// <returns>An RGB image of the same size: 255 on edges, 0 elsewhere.</returns>
    public static ImageInput Detect(ImageInput image, int low = DefaultLow, int high = DefaultHigh)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (low > high)
        {
            (low, high) = (high, low);
        }

        int width = image.Width;
        int height = image.Height;
        var rgb = image.Rgb.Span;
        var gx = new int[width * height];
        var gy = new int[width * height];
        var magnitude = new int[width * height];
        for (int y = 0; y < height; y++)
        {
            int up = Math.Max(y - 1, 0) * width;
            int row = y * width;
            int down = Math.Min(y + 1, height - 1) * width;
            for (int x = 0; x < width; x++)
            {
                int left = Math.Max(x - 1, 0);
                int right = Math.Min(x + 1, width - 1);
                int best = -1;
                for (int c = 0; c < 3; c++)
                {
                    int ul = rgb[3 * (up + left) + c], uc = rgb[3 * (up + x) + c], ur = rgb[3 * (up + right) + c];
                    int ml = rgb[3 * (row + left) + c], mr = rgb[3 * (row + right) + c];
                    int dl = rgb[3 * (down + left) + c], dc = rgb[3 * (down + x) + c], dr = rgb[3 * (down + right) + c];
                    int dx = ur + 2 * mr + dr - ul - 2 * ml - dl;
                    int dy = dl + 2 * dc + dr - ul - 2 * uc - ur;
                    int m = Math.Abs(dx) + Math.Abs(dy);
                    if (m > best)
                    {
                        best = m;
                        gx[row + x] = dx;
                        gy[row + x] = dy;
                    }
                }

                magnitude[row + x] = best;
            }
        }

        // Non-maximum suppression: 2 = strong, 1 = weak candidate, 0 = none.
        var state = new byte[width * height];
        var stack = new Stack<int>();
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int index = y * width + x;
                int m = magnitude[index];
                if (m <= low)
                {
                    continue;
                }

                long ax = Math.Abs(gx[index]);
                long ay = (long)Math.Abs(gy[index]) << Shift;
                long tan22x = ax * Tan22;
                bool maximum;
                if (ay < tan22x)
                {
                    maximum = m > At(magnitude, width, height, x - 1, y) && m >= At(magnitude, width, height, x + 1, y);
                }
                else if (ay > tan22x + (ax << (Shift + 1)))
                {
                    maximum = m > At(magnitude, width, height, x, y - 1) && m >= At(magnitude, width, height, x, y + 1);
                }
                else
                {
                    int s = (gx[index] ^ gy[index]) < 0 ? -1 : 1;
                    maximum = m > At(magnitude, width, height, x - s, y - 1) && m > At(magnitude, width, height, x + s, y + 1);
                }

                if (!maximum)
                {
                    continue;
                }

                if (m > high)
                {
                    state[index] = 2;
                    stack.Push(index);
                }
                else
                {
                    state[index] = 1;
                }
            }
        }

        // Hysteresis: weak pixels connected (8 neighbours) to a strong one become edges.
        while (stack.Count > 0)
        {
            int index = stack.Pop();
            int x = index % width;
            int y = index / width;
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    int nx = x + dx;
                    int ny = y + dy;
                    if ((dx | dy) == 0 || nx < 0 || ny < 0 || nx >= width || ny >= height)
                    {
                        continue;
                    }

                    int neighbour = ny * width + nx;
                    if (state[neighbour] == 1)
                    {
                        state[neighbour] = 2;
                        stack.Push(neighbour);
                    }
                }
            }
        }

        var output = new byte[width * height * 3];
        for (int i = 0; i < state.Length; i++)
        {
            if (state[i] == 2)
            {
                output[3 * i] = output[3 * i + 1] = output[3 * i + 2] = 255;
            }
        }

        return new ImageInput(width, height, output);
    }

    /// <summary>The magnitude at (x, y), 0 outside the image (as OpenCV's zero-padded magnitude buffer).</summary>
    private static int At(int[] magnitude, int width, int height, int x, int y)
        => x < 0 || y < 0 || x >= width || y >= height ? 0 : magnitude[y * width + x];
}
