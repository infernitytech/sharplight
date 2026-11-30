namespace Sharplight.ThreeD;

/// <summary>
/// Bilinear sampling of triplanes as PyTorch's <c>grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False)</c> does it: plane xy is read at
/// (u = x, v = y), xz at (x, z), yz at (y, z), with u along a plane's width and v along its height, coordinates normalized to [−1, 1].
/// </summary>
internal static class TriplaneSampler
{
    /// <summary>
    /// The normalized coordinates of an <paramref name="resolution"/>-point grid axis over [−radius, radius], computed in float32 as TripoSR does
    /// (<c>torch.linspace(0, 1, R)</c> scaled to the cube, then to [−1, 1]).
    /// </summary>
    /// <param name="resolution">Points along the axis.</param>
    /// <param name="radius">Half the cube's side.</param>
    public static float[] GridCoordinates(int resolution, float radius)
    {
        var values = new float[resolution];
        float step = 1f / (resolution - 1);
        float span = (float)((double)radius - (-(double)radius));
        for (int i = 0; i < resolution; i++)
        {
            // torch.linspace counts from the start for the first half and back from the end for the second.
            float t = i < resolution / 2 ? step * i : 1f - (step * (resolution - 1 - i));
            float p = (t * span) + (-radius);
            values[i] = ((p - (-radius)) / span * 2f) + (-1f);
        }

        return values;
    }

    /// <summary>
    /// Plane <paramref name="plane"/> sampled at every (u, v) pair of <paramref name="coordinates"/>: [u index, v index, channel].
    /// </summary>
    /// <param name="planes">The triplanes [3, channels, height, width].</param>
    /// <param name="plane">The plane (0 xy, 1 xz, 2 yz).</param>
    /// <param name="channels">Channels per plane.</param>
    /// <param name="height">Plane height.</param>
    /// <param name="width">Plane width.</param>
    /// <param name="coordinates">The normalized coordinates along both axes.</param>
    public static float[] Lattice(ReadOnlySpan<float> planes, int plane, int channels, int height, int width, float[] coordinates)
    {
        int n = coordinates.Length;
        var u = coordinates.Select(c => Tap(c, width)).ToArray();
        var v = coordinates.Select(c => Tap(c, height)).ToArray();
        var output = new float[n * n * channels];
        int area = height * width;
        var source = planes.Slice(plane * channels * area, channels * area).ToArray();
        Parallel.For(0, n, a =>
        {
            var (x0, wx0, x1, wx1) = u[a];
            for (int b = 0; b < n; b++)
            {
                var (y0, wy0, y1, wy1) = v[b];
                int o = ((a * n) + b) * channels;
                for (int c = 0; c < channels; c++)
                {
                    output[o + c] = Bilinear(source, c * area, width, x0, wx0, x1, wx1, y0, wy0, y1, wy1);
                }
            }
        });
        return output;
    }

    /// <summary>The three planes' features at the normalized point (x, y, z): xy channels, then xz, then yz.</summary>
    /// <param name="planes">The triplanes [3, channels, height, width].</param>
    /// <param name="channels">Channels per plane.</param>
    /// <param name="height">Plane height.</param>
    /// <param name="width">Plane width.</param>
    /// <param name="x">Normalized x.</param>
    /// <param name="y">Normalized y.</param>
    /// <param name="z">Normalized z.</param>
    /// <param name="features">Receives the 3 · channels features.</param>
    public static void Sample(float[] planes, int channels, int height, int width, float x, float y, float z, Span<float> features)
    {
        int area = height * width;
        for (int p = 0; p < 3; p++)
        {
            float pu = p == 2 ? y : x;
            float pv = p == 0 ? y : z;
            var (x0, wx0, x1, wx1) = Tap(pu, width);
            var (y0, wy0, y1, wy1) = Tap(pv, height);
            for (int c = 0; c < channels; c++)
            {
                features[(p * channels) + c] = Bilinear(planes, ((p * channels) + c) * area, width, x0, wx0, x1, wx1, y0, wy0, y1, wy1);
            }
        }
    }

    // The two taps along one axis; taps outside the plane get weight 0 (zero padding).
    private static (int I0, float W0, int I1, float W1) Tap(float coordinate, int size)
    {
        float pixel = (((coordinate + 1f) * size) - 1f) / 2f;
        int i0 = (int)MathF.Floor(pixel);
        float w1 = pixel - i0;
        float w0 = i0 + 1 - pixel;
        return (i0, i0 >= 0 && i0 < size ? w0 : 0f, i0 + 1, i0 + 1 >= 0 && i0 + 1 < size ? w1 : 0f);
    }

    // grid_sample's sum order: nw, ne, sw, se.
    private static float Bilinear(float[] source, int offset, int width, int x0, float wx0, int x1, float wx1, int y0, float wy0, int y1, float wy1)
    {
        float sum = 0;
        if (wy0 != 0)
        {
            if (wx0 != 0)
            {
                sum += source[offset + (y0 * width) + x0] * (wx0 * wy0);
            }

            if (wx1 != 0)
            {
                sum += source[offset + (y0 * width) + x1] * (wx1 * wy0);
            }
        }

        if (wy1 != 0)
        {
            if (wx0 != 0)
            {
                sum += source[offset + (y1 * width) + x0] * (wx0 * wy1);
            }

            if (wx1 != 0)
            {
                sum += source[offset + (y1 * width) + x1] * (wx1 * wy1);
            }
        }

        return sum;
    }
}
