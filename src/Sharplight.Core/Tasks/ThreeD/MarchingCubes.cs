namespace Sharplight.ThreeD;

/// <summary>
/// Iso-surface extraction from a sampled scalar field (Lorensen and Cline's marching cubes with the classic case tables). Vertices sit on the grid
/// edges the surface crosses, placed by linear interpolation, and are shared between neighbouring cells.
/// </summary>
public static class MarchingCubes
{
    // Corner offsets (x, y, z) in the tables' numbering.
    private static ReadOnlySpan<byte> CornerX => [0, 1, 1, 0, 0, 1, 1, 0];

    private static ReadOnlySpan<byte> CornerY => [0, 0, 1, 1, 0, 0, 1, 1];

    private static ReadOnlySpan<byte> CornerZ => [0, 0, 0, 0, 1, 1, 1, 1];

    // Edge e joins corners EdgeA[e] and EdgeB[e].
    private static ReadOnlySpan<byte> EdgeA => [0, 1, 3, 0, 4, 5, 7, 4, 0, 1, 2, 3];

    private static ReadOnlySpan<byte> EdgeB => [1, 2, 2, 3, 5, 6, 6, 7, 4, 5, 6, 7];

    // Axis of edge e (0 x, 1 y, 2 z).
    private static ReadOnlySpan<byte> EdgeAxis => [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2];

    /// <summary>
    /// Extracts the surface where <paramref name="field"/> crosses <paramref name="level"/>. The field holds <c>nx · ny · nz</c> samples, x-major (sample
    /// (i, j, k) at <c>(i · ny + j) · nz + k</c>); the inside is where the field is above the level. Positions are in grid units (vertex x between 0 and
    /// nx − 1, …); triangles wind counter-clockwise seen from outside. NaN samples count as outside.
    /// </summary>
    /// <param name="field">The samples.</param>
    /// <param name="nx">Samples along x.</param>
    /// <param name="ny">Samples along y.</param>
    /// <param name="nz">Samples along z.</param>
    /// <param name="level">The iso level.</param>
    /// <returns>Vertex positions (x, y, z per vertex) and triangle indices.</returns>
    /// <exception cref="ArgumentException">The field's length is not <c>nx · ny · nz</c>, or an axis has fewer than two samples.</exception>
    public static (float[] Positions, int[] Indices) Extract(ReadOnlySpan<float> field, int nx, int ny, int nz, float level)
    {
        if (nx < 2 || ny < 2 || nz < 2)
        {
            throw new ArgumentException("Every axis needs at least two samples.");
        }

        if (field.Length != (long)nx * ny * nz)
        {
            throw new ArgumentException($"Expected {(long)nx * ny * nz} samples for {nx}x{ny}x{nz}, got {field.Length}.", nameof(field));
        }

        var positions = new List<float>();
        var indices = new List<int>();
        var vertexOfEdge = new Dictionary<long, int>();
        Span<float> v = stackalloc float[8];
        Span<int> cut = stackalloc int[12];
        long sy = nz;
        long sx = (long)ny * nz;
        var masks = MarchingCubesTables.EdgeMasks;
        var triangles = MarchingCubesTables.Triangles;
        for (int i = 0; i < nx - 1; i++)
        {
            for (int j = 0; j < ny - 1; j++)
            {
                for (int k = 0; k < nz - 1; k++)
                {
                    int cube = 0;
                    for (int m = 0; m < 8; m++)
                    {
                        long index = ((i + CornerX[m]) * sx) + ((j + CornerY[m]) * sy) + k + CornerZ[m];
                        v[m] = field[(int)index];
                        if (!(v[m] > level))
                        {
                            cube |= 1 << m;
                        }
                    }

                    int edges = masks[cube];
                    if (edges == 0)
                    {
                        continue;
                    }

                    for (int e = 0; e < 12; e++)
                    {
                        if ((edges & (1 << e)) == 0)
                        {
                            continue;
                        }

                        int a = EdgeA[e];
                        int b = EdgeB[e];
                        // The edge's lower corner (the one with the smaller coordinate along its axis) names it.
                        int lower = EdgeAxis[e] switch
                        {
                            0 => CornerX[a] < CornerX[b] ? a : b,
                            1 => CornerY[a] < CornerY[b] ? a : b,
                            _ => CornerZ[a] < CornerZ[b] ? a : b,
                        };
                        long corner = ((i + CornerX[lower]) * sx) + ((j + CornerY[lower]) * sy) + k + CornerZ[lower];
                        long key = (corner * 3) + EdgeAxis[e];
                        if (!vertexOfEdge.TryGetValue(key, out int vertex))
                        {
                            float va = v[a];
                            float vb = v[b];
                            float t = Interpolation(va, vb, level);
                            vertex = positions.Count / 3;
                            positions.Add(i + CornerX[a] + (t * (CornerX[b] - CornerX[a])));
                            positions.Add(j + CornerY[a] + (t * (CornerY[b] - CornerY[a])));
                            positions.Add(k + CornerZ[a] + (t * (CornerZ[b] - CornerZ[a])));
                            vertexOfEdge[key] = vertex;
                        }

                        cut[e] = vertex;
                    }

                    var row = triangles.Slice(cube * 16, 16);
                    for (int t = 0; t < 16 && row[t] >= 0; t += 3)
                    {
                        // With the below-level corners as the case bits, the tables' order winds counter-clockwise seen from the below-level side.
                        indices.Add(cut[row[t]]);
                        indices.Add(cut[row[t + 1]]);
                        indices.Add(cut[row[t + 2]]);
                    }
                }
            }
        }

        return ([.. positions], [.. indices]);
    }

    private static float Interpolation(float va, float vb, float level)
    {
        float d = vb - va;
        if (float.IsNaN(va) || float.IsNaN(vb) || !float.IsFinite(d) || Math.Abs(d) < 1e-12f)
        {
            // Infinite or NaN samples: put the vertex at the finite corner's side, or halfway.
            return float.IsFinite(va) && !float.IsFinite(vb) ? 0f : !float.IsFinite(va) && float.IsFinite(vb) ? 1f : 0.5f;
        }

        return Math.Clamp((level - va) / d, 0f, 1f);
    }
}
