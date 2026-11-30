namespace Sharplight.ThreeD;

/// <summary>
/// Samples a shape's field on a cubic grid, coarse to fine (Hunyuan3D's <c>HierarchicalVolumeDecoding</c>): the whole coarsest grid, then on each doubled grid
/// only the points near the surface found so far. Points never evaluated keep the value of their coarse neighbour, whose sign is theirs.
/// </summary>
internal static class ShapeVolume
{
    // Grids whose half is still this fine are refined from it.
    private const int MinResolution = 63;

    // Coarse points whose field is this small count as near the surface even without a sign change next to them.
    private const float NearSurface = 0.95f;

    /// <summary>The grids (cells per side) of a <paramref name="resolution"/>, coarsest first.</summary>
    /// <param name="resolution">The finest grid's cells per side.</param>
    public static IReadOnlyList<int> Levels(int resolution)
    {
        var levels = new List<int> { resolution };
        while (levels[^1] % 2 == 0 && levels[^1] / 2 >= MinResolution)
        {
            levels.Add(levels[^1] / 2);
        }

        levels.Reverse();
        return levels;
    }

    /// <summary>Samples the field at the (resolution + 1)³ points of the cube [−bounds, bounds]³, x-major.</summary>
    /// <param name="resolution">Cells per side.</param>
    /// <param name="bounds">The cube's half side.</param>
    /// <param name="batch">Points per call of <paramref name="query"/> at most.</param>
    /// <param name="query">Evaluates points: (coordinates [count · 3], results [count]).</param>
    /// <param name="dense">Evaluate every point of the finest grid instead of refining.</param>
    /// <param name="progress">Receives the share of grid levels done.</param>
    /// <param name="cancellationToken">Stops between batches.</param>
    public static float[] Sample(int resolution, float bounds, int batch, Action<float[], float[], int> query, bool dense = false,
        IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        var levels = dense ? [resolution] : Levels(resolution);
        float[] field = [];
        for (int level = 0; level < levels.Count; level++)
        {
            int r = levels[level];
            int side = r + 1;
            bool[]? wanted = null;
            if (level == 0)
            {
                field = new float[checked(side * side * side)];
            }
            else
            {
                int coarse = levels[level - 1] + 1;
                wanted = Refine(field, coarse, side, last: level == levels.Count - 1);
                field = Upsample(field, coarse, side);
            }

            double start = (double)level / levels.Count;
            var report = progress is null ? null : (Action<double>)(share => progress.Report(start + (share / levels.Count)));
            Evaluate(field, wanted, r, bounds, batch, query, report, cancellationToken);
        }

        return field;
    }

    private static void Evaluate(float[] field, bool[]? wanted, int resolution, float bounds, int batch, Action<float[], float[], int> query,
        Action<double>? report, CancellationToken cancellationToken)
    {
        int side = resolution + 1;
        int area = side * side;
        var axis = new float[side];
        for (int i = 0; i < side; i++)
        {
            axis[i] = (float)(-(double)bounds + (2.0 * bounds * i / resolution));
        }

        var points = new float[3 * batch];
        var results = new float[batch];
        var targets = new int[batch];
        int count = 0;
        void Flush(int done)
        {
            cancellationToken.ThrowIfCancellationRequested();
            query(points, results, count);
            for (int i = 0; i < count; i++)
            {
                field[targets[i]] = results[i];
            }

            count = 0;
            report?.Invoke((double)done / field.Length);
        }

        for (int p = 0; p < field.Length; p++)
        {
            if (wanted is not null && !wanted[p])
            {
                continue;
            }

            points[3 * count] = axis[p / area];
            points[(3 * count) + 1] = axis[p / side % side];
            points[(3 * count) + 2] = axis[p % side];
            targets[count++] = p;
            if (count == batch)
            {
                Flush(p + 1);
            }
        }

        if (count > 0)
        {
            Flush(field.Length);
        }
    }

    // The fine grid's points to evaluate. As in the authors' code: coarse points near the surface (dilated once unless this is the finest grid), their fine
    // points dilated once (twice on the finest grid).
    private static bool[] Refine(float[] field, int coarse, int side, bool last)
    {
        var near = new bool[field.Length];
        int area = coarse * coarse;
        Parallel.For(0, coarse, x =>
        {
            for (int y = 0; y < coarse; y++)
            {
                for (int z = 0; z < coarse; z++)
                {
                    int p = (x * area) + (y * coarse) + z;
                    float v = field[p];
                    int sign = MathF.Sign(v);
                    near[p] = MathF.Abs(v) < NearSurface
                        || (x > 0 && MathF.Sign(field[p - area]) != sign) || (x < coarse - 1 && MathF.Sign(field[p + area]) != sign)
                        || (y > 0 && MathF.Sign(field[p - coarse]) != sign) || (y < coarse - 1 && MathF.Sign(field[p + coarse]) != sign)
                        || (z > 0 && MathF.Sign(field[p - 1]) != sign) || (z < coarse - 1 && MathF.Sign(field[p + 1]) != sign);
                }
            }
        });

        if (!last)
        {
            near = Dilate(near, coarse);
        }

        var wanted = new bool[side * side * side];
        Parallel.For(0, coarse, x =>
        {
            for (int y = 0; y < coarse; y++)
            {
                for (int z = 0; z < coarse; z++)
                {
                    wanted[(2 * x * side * side) + (2 * y * side) + (2 * z)] = near[(x * area) + (y * coarse) + z];
                }
            }
        });
        wanted = Dilate(wanted, side);
        return last ? Dilate(wanted, side) : wanted;
    }

    // Dilation by the 3×3×3 cube, one axis at a time.
    private static bool[] Dilate(bool[] source, int side)
    {
        int area = side * side;
        foreach (int step in (ReadOnlySpan<int>)[1, side, area])
        {
            var input = source;
            var output = new bool[input.Length];
            int stride = step;
            Parallel.For(0, side, x =>
            {
                for (int p = x * area; p < (x + 1) * area; p++)
                {
                    int at = p / stride % side;
                    output[p] = input[p] || (at > 0 && input[p - stride]) || (at < side - 1 && input[p + stride]);
                }
            });
            source = output;
        }

        return source;
    }

    private static float[] Upsample(float[] field, int coarse, int side)
    {
        var fine = new float[checked(side * side * side)];
        Parallel.For(0, side, x =>
        {
            for (int y = 0; y < side; y++)
            {
                int row = (((x / 2) * coarse) + (y / 2)) * coarse;
                int target = ((x * side) + y) * side;
                for (int z = 0; z < side; z++)
                {
                    fine[target + z] = field[row + (z / 2)];
                }
            }
        });
        return fine;
    }
}
