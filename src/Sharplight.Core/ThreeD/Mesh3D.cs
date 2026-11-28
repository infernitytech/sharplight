using System.Numerics;

namespace Sharplight.ThreeD;

/// <summary>
/// A 3D object: vertex positions with optional vertex colours and normals, joined into triangles by <see cref="Indices"/> (a triangle mesh) or not at all (a point
/// cloud). Units are the model's (image-to-3D models put the object in a cube of side 1 or 2 around the origin), the axes right-handed with +Y up; triangles wind
/// counter-clockwise seen from outside. The arrays are not copied.
/// </summary>
public sealed class Mesh3D
{
    /// <param name="positions">x, y, z per vertex.</param>
    /// <param name="indices">Three vertex indices per triangle; empty for a point cloud.</param>
    /// <param name="colors">r, g, b per vertex (0 to 255), or <see langword="null"/>.</param>
    /// <param name="normals">The unit normal per vertex, or <see langword="null"/> (<see cref="ComputeNormals"/> derives them from the triangles).</param>
    /// <exception cref="ArgumentException">An array's length does not fit the vertex count, or an index is out of range.</exception>
    public Mesh3D(float[] positions, int[] indices, byte[]? colors = null, float[]? normals = null)
    {
        ArgumentNullException.ThrowIfNull(positions);
        ArgumentNullException.ThrowIfNull(indices);
        if (positions.Length % 3 != 0)
        {
            throw new ArgumentException($"Positions hold x, y, z per vertex; {positions.Length} values is not a multiple of 3.", nameof(positions));
        }

        int vertices = positions.Length / 3;
        if (indices.Length % 3 != 0)
        {
            throw new ArgumentException($"Indices hold three vertices per triangle; {indices.Length} values is not a multiple of 3.", nameof(indices));
        }

        foreach (int index in indices)
        {
            if ((uint)index >= (uint)vertices)
            {
                throw new ArgumentException($"Index {index} is outside the {vertices} vertices.", nameof(indices));
            }
        }

        if (colors is not null && colors.Length != positions.Length)
        {
            throw new ArgumentException($"Colors hold r, g, b per vertex: expected {positions.Length} bytes, got {colors.Length}.", nameof(colors));
        }

        if (normals is not null && normals.Length != positions.Length)
        {
            throw new ArgumentException($"Normals hold x, y, z per vertex: expected {positions.Length} values, got {normals.Length}.", nameof(normals));
        }

        Positions = positions;
        Indices = indices;
        Colors = colors;
        Normals = normals;
    }

    /// <summary>x, y, z per vertex.</summary>
    public float[] Positions { get; }

    /// <summary>Three vertex indices per triangle; empty for a point cloud.</summary>
    public int[] Indices { get; }

    /// <summary>r, g, b per vertex, or <see langword="null"/>.</summary>
    public byte[]? Colors { get; }

    /// <summary>The unit normal per vertex, or <see langword="null"/>.</summary>
    public float[]? Normals { get; }

    /// <summary>The number of vertices (points of a point cloud).</summary>
    public int VertexCount => Positions.Length / 3;

    /// <summary>The number of triangles (0 for a point cloud).</summary>
    public int TriangleCount => Indices.Length / 3;

    /// <summary>Whether this is a point cloud (no triangles) or a triangle mesh.</summary>
    public MeshOutputKind Kind => Indices.Length == 0 ? MeshOutputKind.PointCloud : MeshOutputKind.TriangleMesh;

    /// <summary>The position of vertex <paramref name="index"/>.</summary>
    /// <param name="index">The vertex.</param>
    public Vector3 Position(int index) => new(Positions[3 * index], Positions[(3 * index) + 1], Positions[(3 * index) + 2]);

    /// <summary>The smallest and largest coordinate on each axis; both zero for an empty mesh.</summary>
    public (Vector3 Min, Vector3 Max) GetBounds()
    {
        if (VertexCount == 0)
        {
            return (Vector3.Zero, Vector3.Zero);
        }

        var min = new Vector3(float.PositiveInfinity);
        var max = new Vector3(float.NegativeInfinity);
        for (int i = 0; i < VertexCount; i++)
        {
            var p = Position(i);
            min = Vector3.Min(min, p);
            max = Vector3.Max(max, p);
        }

        return (min, max);
    }

    /// <summary>
    /// Vertex normals from the triangles: the area-weighted sum of the faces around each vertex, normalized (a vertex in no triangle, and every vertex of a point
    /// cloud, gets zero).
    /// </summary>
    public float[] ComputeNormals()
    {
        var sums = new Vector3[VertexCount];
        for (int t = 0; t < Indices.Length; t += 3)
        {
            int a = Indices[t];
            int b = Indices[t + 1];
            int c = Indices[t + 2];
            var pa = Position(a);
            var face = Vector3.Cross(Position(b) - pa, Position(c) - pa);
            sums[a] += face;
            sums[b] += face;
            sums[c] += face;
        }

        var normals = new float[Positions.Length];
        for (int i = 0; i < sums.Length; i++)
        {
            float length = sums[i].Length();
            if (length > 0)
            {
                var n = sums[i] / length;
                normals[3 * i] = n.X;
                normals[(3 * i) + 1] = n.Y;
                normals[(3 * i) + 2] = n.Z;
            }
        }

        return normals;
    }

    /// <summary>This mesh with <see cref="Normals"/> set from <see cref="ComputeNormals"/> when it has triangles and no normals; otherwise this mesh.</summary>
    public Mesh3D WithNormals() => Normals is not null || Indices.Length == 0 ? this : new Mesh3D(Positions, Indices, Colors, ComputeNormals());
}
