using System.Numerics;

namespace Sharplight.ThreeD;

/// <summary>
/// The host part of VGGT's tracker (the authors' <c>BaseTrackerPredictor</c>, from co-tracker / VGGSfM): the queries start at their view-0 position in every
/// view, and each iteration samples a correlation pyramid around the current positions (levels of 2x2 average pooling, a (2r + 1)² window of bilinear samples
/// with zero padding per level), embeds each position's motion from view 0 and runs <see cref="ReconstructionGraphs.TrackUpdate"/> (<see cref="Step"/>), whose
/// deltas move the positions of the later views and whose features replace the track features. View 0 stays at the query. Positions are feature-map pixels
/// (image pixels / stride), pixel centres at integers (align_corners sampling).
/// </summary>
internal sealed class MultiViewTracking
{
    // The tracker's motion scale (max_scale) and the 2-D sine / cosine table's base.
    private const float MaxScale = 518f;
    private const double TableBase = 10000.0;

    private readonly int _iterations;
    private readonly int _stride;
    private readonly int _channels;
    private readonly int _levels;
    private readonly int _radius;

    public MultiViewTracking(int iterations, int stride, int channels, int levels, int radius)
    {
        _iterations = iterations;
        _stride = stride;
        _channels = channels;
        _levels = levels;
        _radius = radius;
    }

    /// <summary>One iteration's network part: inputs and outputs of <see cref="ReconstructionGraphs.TrackUpdate"/>, rows point-major.</summary>
    /// <param name="Correlations">[rows, levels · (2r + 1)²].</param>
    /// <param name="Flows">[rows, C + 4].</param>
    /// <param name="State">[rows, C].</param>
    /// <param name="Positions">[rows, 3 C + 4].</param>
    public delegate (float[] Delta, float[] State, float[] Visibility, float[] Confidence) Step(float[] Correlations, float[] Flows, float[] State, float[] Positions);

    /// <summary>The track features' channels C.</summary>
    public int Channels => _channels;

    /// <summary>The correlation width per row.</summary>
    public int CorrelationWidth => _levels * (2 * _radius + 1) * (2 * _radius + 1);

    /// <summary>The position embedding width per row (the update transformer's input width).</summary>
    public int PositionWidth => (3 * _channels) + 4;

    /// <summary>Tracks <paramref name="queries"/> (pixels of the first prepared view) through the views.</summary>
    /// <param name="features">The track feature maps [views, height · width, C] (channels last, after the tracker's norm).</param>
    /// <param name="views">The views.</param>
    /// <param name="height">The maps' height (image height / stride).</param>
    /// <param name="width">The maps' width.</param>
    /// <param name="queries">The query points in image pixels of view 0.</param>
    /// <param name="step">Runs one iteration's network part.</param>
    /// <param name="cancellationToken">Stops between iterations.</param>
    /// <returns>Per view and query: the position in image pixels, the visibility and the confidence (after the sigmoid).</returns>
    public (Vector2[][] Positions, float[][] Visibility, float[][] Confidence) Track(float[] features, int views, int height, int width, IReadOnlyList<Vector2> queries,
        Step step, CancellationToken cancellationToken = default)
    {
        int n = queries.Count;
        int rows = n * views;
        int c = _channels;
        var pyramid = Pyramid(features, views, height, width);
        var start = new Vector2[n];
        for (int q = 0; q < n; q++)
        {
            start[q] = queries[q] / _stride;
        }

        // coords[row] for row = point · views + view.
        var coords = new Vector2[rows];
        var state = new float[(long)rows * c];
        var positions = new float[(long)rows * PositionWidth];
        Parallel.For(0, n, q =>
        {
            var feature = new float[c];
            SampleBorder(pyramid[0].Maps, 0, pyramid[0].Height, pyramid[0].Width, c, start[q], feature);
            var embedding = new float[PositionWidth];
            PositionEmbedding(start[q], height, width, embedding);
            for (int s = 0; s < views; s++)
            {
                int row = (q * views) + s;
                coords[row] = start[q];
                feature.CopyTo(state.AsSpan(row * c, c));
                embedding.CopyTo(positions.AsSpan(row * PositionWidth, PositionWidth));
            }
        });

        float[] visibility = [];
        float[] confidence = [];
        var correlations = new float[(long)rows * CorrelationWidth];
        var flows = new float[(long)rows * (c + 4)];
        for (int it = 0; it < _iterations; it++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var current = state;
            Parallel.For(0, rows, row =>
            {
                int s = row % views;
                Correlate(pyramid, s, current.AsSpan(row * c, c), coords[row], correlations.AsSpan(row * CorrelationWidth, CorrelationWidth));
                FlowEmbedding(coords[row] - coords[row - s], flows.AsSpan(row * (c + 4), c + 4));
            });

            var (delta, next, vis, conf) = step(correlations, flows, state, positions);
            for (int row = 0; row < rows; row++)
            {
                if (row % views != 0)
                {
                    coords[row] += new Vector2(delta[2 * row], delta[(2 * row) + 1]);
                }
            }

            state = next;
            visibility = vis;
            confidence = conf;
        }

        var result = new Vector2[views][];
        var visible = new float[views][];
        var sure = new float[views][];
        for (int s = 0; s < views; s++)
        {
            result[s] = new Vector2[n];
            visible[s] = new float[n];
            sure[s] = new float[n];
            for (int q = 0; q < n; q++)
            {
                int row = (q * views) + s;
                result[s][q] = coords[row] * _stride;
                visible[s][q] = Sigmoid(visibility[row]);
                sure[s][q] = Sigmoid(confidence[row]);
            }
        }

        return (result, visible, sure);
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    private sealed record Level(float[] Maps, int Height, int Width);

    // Level 0 is the maps themselves, each further level a 2x2 average pool (floor) of the previous one.
    private Level[] Pyramid(float[] features, int views, int height, int width)
    {
        var levels = new Level[_levels];
        levels[0] = new Level(features, height, width);
        int c = _channels;
        for (int l = 1; l < _levels; l++)
        {
            var previous = levels[l - 1];
            int h = previous.Height / 2;
            int w = previous.Width / 2;
            var maps = new float[(long)views * h * w * c];
            Parallel.For(0, views * h, vy =>
            {
                int v = vy / h;
                int y = vy % h;
                for (int x = 0; x < w; x++)
                {
                    long o = ((((long)v * h) + y) * w + x) * c;
                    long a = ((((long)v * previous.Height) + (2 * y)) * previous.Width + (2 * x)) * c;
                    long bOffset = a + ((long)previous.Width * c);
                    for (int k = 0; k < c; k++)
                    {
                        maps[o + k] = (previous.Maps[a + k] + previous.Maps[a + c + k] + previous.Maps[bOffset + k] + previous.Maps[bOffset + c + k]) / 4f;
                    }
                }
            });
            levels[l] = new Level(maps, h, w);
        }

        return levels;
    }

    // Bilinear sample of view `view`'s map at p with the border clamp (grid_sample padding "border", align_corners).
    private static void SampleBorder(float[] maps, int view, int height, int width, int c, Vector2 p, Span<float> output)
    {
        float x = Math.Clamp(p.X, 0, width - 1);
        float y = Math.Clamp(p.Y, 0, height - 1);
        int x0 = (int)MathF.Floor(x);
        int y0 = (int)MathF.Floor(y);
        int x1 = Math.Min(x0 + 1, width - 1);
        int y1 = Math.Min(y0 + 1, height - 1);
        float wx1 = x - x0;
        float wy1 = y - y0;
        float wx0 = (x0 + 1) - x;
        float wy0 = (y0 + 1) - y;
        long b = (long)view * height * width;
        long nw = (b + ((long)y0 * width) + x0) * c;
        long ne = (b + ((long)y0 * width) + x1) * c;
        long sw = (b + ((long)y1 * width) + x0) * c;
        long se = (b + ((long)y1 * width) + x1) * c;
        for (int k = 0; k < c; k++)
        {
            output[k] = (wx0 * wy0 * maps[nw + k]) + (wx1 * wy0 * maps[ne + k]) + (wx0 * wy1 * maps[sw + k]) + (wx1 * wy1 * maps[se + k]);
        }
    }

    // The correlation of the track feature with every level's map, sampled at the (2r + 1)² window around the position: the window's offsets are integers,
    // so all its samples share the bilinear weights and read a (2r + 2)² grid of dot products (zero outside the map). Sample (a, b) moves x by a − r and y by
    // b − r and is stored at a · (2r + 1) + b, as the authors' meshgrid(dy, dx, "ij") stacks it.
    private void Correlate(Level[] pyramid, int view, ReadOnlySpan<float> target, Vector2 position, Span<float> output)
    {
        int c = _channels;
        int r = _radius;
        int window = (2 * r) + 1;
        int grid = window + 1;
        Span<float> dots = stackalloc float[grid * grid];
        float norm = 1f / MathF.Sqrt(c);
        for (int l = 0; l < pyramid.Length; l++)
        {
            var level = pyramid[l];
            float cx = position.X / (1 << l);
            float cy = position.Y / (1 << l);
            int x0 = (int)MathF.Floor(cx);
            int y0 = (int)MathF.Floor(cy);
            float fx = cx - x0;
            float fy = cy - y0;
            long b = (long)view * level.Height * level.Width;
            for (int i = 0; i < grid; i++)
            {
                int px = x0 + i - r;
                for (int j = 0; j < grid; j++)
                {
                    int py = y0 + j - r;
                    float dot = 0;
                    if (px >= 0 && px < level.Width && py >= 0 && py < level.Height)
                    {
                        var map = level.Maps.AsSpan((int)((b + ((long)py * level.Width) + px) * c), c);
                        dot = Dot(target, map) * norm;
                    }

                    dots[(i * grid) + j] = dot;
                }
            }

            var o = output.Slice(l * window * window, window * window);
            float w00 = (1 - fx) * (1 - fy);
            float w10 = fx * (1 - fy);
            float w01 = (1 - fx) * fy;
            float w11 = fx * fy;
            for (int a = 0; a < window; a++)
            {
                for (int bIndex = 0; bIndex < window; bIndex++)
                {
                    o[(a * window) + bIndex] = (w00 * dots[(a * grid) + bIndex]) + (w10 * dots[((a + 1) * grid) + bIndex])
                        + (w01 * dots[(a * grid) + bIndex + 1]) + (w11 * dots[((a + 1) * grid) + bIndex + 1]);
                }
            }
        }
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0;
        int i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var acc = Vector<float>.Zero;
            for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                acc += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
            }

            sum = Vector.Sum(acc);
        }

        for (; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }

    // get_2d_embedding(flow, C / 2, cat_coords=False) followed by flow / 518 twice: per axis C / 2 values, sin at even and cos at odd entries with the
    // frequencies 0, 2, 4, … times 1000 / (C / 2).
    private void FlowEmbedding(Vector2 flow, Span<float> output)
    {
        int half = _channels / 2;
        float step = 1000f / half;
        for (int j = 0; j < half / 2; j++)
        {
            float frequency = 2 * j * step;
            output[2 * j] = MathF.Sin(flow.X * frequency);
            output[(2 * j) + 1] = MathF.Cos(flow.X * frequency);
            output[half + (2 * j)] = MathF.Sin(flow.Y * frequency);
            output[half + (2 * j) + 1] = MathF.Cos(flow.Y * frequency);
        }

        output[2 * half] = flow.X / MaxScale;
        output[(2 * half) + 1] = flow.Y / MaxScale;
        output[(2 * half) + 2] = flow.X / MaxScale;
        output[(2 * half) + 3] = flow.Y / MaxScale;
    }

    // get_2d_sincos_pos_embed(3 C + 4, (height, width)) sampled at p (border, align_corners): per grid point [sin(x ω) | cos(x ω) | sin(y ω) | cos(y ω)]
    // with ω_k = 10000^(−k / (D / 4)), computed in double and stored as float, then interpolated bilinearly.
    private void PositionEmbedding(Vector2 p, int height, int width, Span<float> output)
    {
        int d = PositionWidth;
        int quarter = d / 4;
        float x = Math.Clamp(p.X, 0, width - 1);
        float y = Math.Clamp(p.Y, 0, height - 1);
        int x0 = (int)MathF.Floor(x);
        int y0 = (int)MathF.Floor(y);
        int x1 = Math.Min(x0 + 1, width - 1);
        int y1 = Math.Min(y0 + 1, height - 1);
        float wx1 = x - x0;
        float wy1 = y - y0;
        float wx0 = (x0 + 1) - x;
        float wy0 = (y0 + 1) - y;
        for (int k = 0; k < quarter; k++)
        {
            double omega = 1.0 / Math.Pow(TableBase, (double)k / quarter);
            float sx0 = (float)Math.Sin(x0 * omega);
            float sx1 = (float)Math.Sin(x1 * omega);
            float cx0 = (float)Math.Cos(x0 * omega);
            float cx1 = (float)Math.Cos(x1 * omega);
            float sy0 = (float)Math.Sin(y0 * omega);
            float sy1 = (float)Math.Sin(y1 * omega);
            float cy0 = (float)Math.Cos(y0 * omega);
            float cy1 = (float)Math.Cos(y1 * omega);

            // The x half varies along x only, the y half along y only; the weights still sum per corner as grid_sample does.
            output[k] = (wx0 * wy0 * sx0) + (wx1 * wy0 * sx1) + (wx0 * wy1 * sx0) + (wx1 * wy1 * sx1);
            output[quarter + k] = (wx0 * wy0 * cx0) + (wx1 * wy0 * cx1) + (wx0 * wy1 * cx0) + (wx1 * wy1 * cx1);
            output[(2 * quarter) + k] = (wx0 * wy0 * sy0) + (wx1 * wy0 * sy0) + (wx0 * wy1 * sy1) + (wx1 * wy1 * sy1);
            output[(3 * quarter) + k] = (wx0 * wy0 * cy0) + (wx1 * wy0 * cy0) + (wx0 * wy1 * cy1) + (wx1 * wy1 * cy1);
        }
    }
}
