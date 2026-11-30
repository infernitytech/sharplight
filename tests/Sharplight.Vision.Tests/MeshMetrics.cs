using System.Numerics;
using Sharplight.ThreeD;

namespace Sharplight.Vision.Tests;

/// <summary>Measures of meshes for the 3D tests.</summary>
internal static class MeshMetrics
{
    /// <summary>The enclosed volume by the divergence theorem: positive when the triangles wind counter-clockwise seen from outside.</summary>
    public static double SignedVolume(Mesh3D mesh)
    {
        double volume = 0;
        ReadOnlySpan<int> indices = mesh.Indices.Span;
        for (int t = 0; t < indices.Length; t += 3)
        {
            var a = mesh.Position(indices[t]);
            volume += Vector3.Dot(a, Vector3.Cross(mesh.Position(indices[t + 1]), mesh.Position(indices[t + 2]))) / 6.0;
        }

        return volume;
    }

    /// <summary>Symmetric mean nearest-vertex distance, with a hash grid.</summary>
    public static double Chamfer(Mesh3D a, Mesh3D b) => (OneWay(a, b) + OneWay(b, a)) / 2;

    private static double OneWay(Mesh3D from, Mesh3D to)
    {
        const float Cell = 0.02f;
        var buckets = new Dictionary<(int, int, int), List<Vector3>>();
        (int, int, int) Key(Vector3 p) => ((int)MathF.Floor(p.X / Cell), (int)MathF.Floor(p.Y / Cell), (int)MathF.Floor(p.Z / Cell));
        for (int v = 0; v < to.VertexCount; v++)
        {
            var p = to.Position(v);
            var key = Key(p);
            if (!buckets.TryGetValue(key, out var list))
            {
                buckets[key] = list = [];
            }

            list.Add(p);
        }

        double sum = 0;
        for (int v = 0; v < from.VertexCount; v++)
        {
            var p = from.Position(v);
            var (x, y, z) = Key(p);
            float best = Cell * 2;
            for (int dx = -1; dx <= 1; dx++)
            {
                for (int dy = -1; dy <= 1; dy++)
                {
                    for (int dz = -1; dz <= 1; dz++)
                    {
                        if (buckets.TryGetValue((x + dx, y + dy, z + dz), out var list))
                        {
                            foreach (var q in list)
                            {
                                best = MathF.Min(best, Vector3.Distance(p, q));
                            }
                        }
                    }
                }
            }

            sum += best;
        }

        return sum / from.VertexCount;
    }
}
