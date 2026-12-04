using System.Numerics;
using Sharplight.Studio.ViewModels.ThreeD;
using Sharplight.ThreeD;

namespace Sharplight.Studio.Controls;

/// <summary>
/// The software renderer behind <see cref="MeshViewer"/>: draws a <see cref="Mesh3D"/> into a BGRA pixel buffer with a depth buffer, smooth (Gouraud) two-sided
/// Lambert shading of the vertex colours under a light from the upper left of the camera, and points as small squares. The object is centred on its bounding box
/// and scaled so its bounding sphere fills the view at zoom 1, seen through a mild perspective; yaw turns it around the vertical axis, pitch tilts it toward the
/// viewer. Needs no GPU, so it renders the same in the headless tests as on screen.
/// </summary>
internal sealed class MeshRasterizer
{
    private static readonly Vector3 s_light = Vector3.Normalize(new Vector3(-0.45f, 0.6f, 0.65f));
    private const float Ambient = 0.28f;
    private const float Diffuse = 0.72f;

    /// <summary>The colour of vertices without one (a neutral clay grey).</summary>
    private static readonly Vector3 s_clay = new(0.78f, 0.76f, 0.72f);

    private readonly Mesh3D _mesh;
    private readonly ReadOnlyMemory<float> _normals;
    private readonly Vector3 _center;
    private readonly float _radius;
    private float[] _depth = [];
    private Vector3[] _screen = [];
    private Vector3[] _shade = [];

    /// <param name="mesh">The object.</param>
    public MeshRasterizer(Mesh3D mesh)
    {
        _mesh = mesh;
        _normals = !mesh.Normals.IsEmpty ? mesh.Normals : (mesh.TriangleCount > 0 ? Normals(mesh) : ReadOnlyMemory<float>.Empty);
        var (min, max) = mesh.GetBounds();
        _center = (min + max) / 2;
        _radius = 0;
        for (int i = 0; i < mesh.VertexCount; i++)
        {
            _radius = MathF.Max(_radius, Vector3.Distance(mesh.Position(i), _center));
        }

        if (_radius <= 0)
        {
            _radius = 1;
        }
    }

    /// <summary>Renders the object.</summary>
    /// <param name="pixels">The target, <paramref name="width"/> × <paramref name="height"/> BGRA pixels (premultiplied, opaque), row-major.</param>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="yaw">Turn around the vertical axis, in radians.</param>
    /// <param name="pitch">Tilt toward the viewer, in radians.</param>
    /// <param name="zoom">Scale; 1 fits the bounding sphere into the view.</param>
    /// <param name="background">The background as BGRA (<c>0xAARRGGBB</c>).</param>
    public void Render(Span<uint> pixels, int width, int height, float yaw, float pitch, float zoom, uint background)
    {
        if (width <= 0 || height <= 0)
        {
            return;
        }

        pixels[..(width * height)].Fill(background);
        if (_depth.Length < width * height)
        {
            _depth = new float[width * height];
        }

        var depth = _depth.AsSpan(0, width * height);
        depth.Fill(float.PositiveInfinity);
        int n = _mesh.VertexCount;
        if (_screen.Length < n)
        {
            _screen = new Vector3[n];
            _shade = new Vector3[n];
        }

        var rotation = Rotation(yaw, pitch);
        float half = MathF.Min(width, height) / 2f;
        bool points = _mesh.TriangleCount == 0;
        var meshColors = _mesh.Colors.Span;
        var normals = _normals.Span;
        for (int i = 0; i < n; i++)
        {
            _screen[i] = Project(_mesh.Position(i), rotation, width, height, zoom);
            var albedo = !meshColors.IsEmpty ? new Vector3(meshColors[3 * i], meshColors[(3 * i) + 1], meshColors[(3 * i) + 2]) / 255f : s_clay;
            float light = 1;
            if (!normals.IsEmpty)
            {
                var normal = Vector3.TransformNormal(new Vector3(normals[3 * i], normals[(3 * i) + 1], normals[(3 * i) + 2]), rotation);
                light = Ambient + (Diffuse * MathF.Abs(Vector3.Dot(normal, s_light)));
            }

            _shade[i] = albedo * light * 255f;
        }

        if (points)
        {
            int size = Math.Max(1, (int)MathF.Round(half / 220f * MathF.Sqrt(zoom)));
            for (int i = 0; i < n; i++)
            {
                Splat(pixels, depth, width, height, _screen[i], _shade[i], size);
            }

            return;
        }

        var indices = _mesh.Indices.Span;
        for (int t = 0; t < indices.Length; t += 3)
        {
            int a = indices[t];
            int b = indices[t + 1];
            int c = indices[t + 2];
            Triangle(pixels, depth, width, height, _screen[a], _screen[b], _screen[c], _shade[a], _shade[b], _shade[c]);
        }
    }

    /// <summary>
    /// Draws <paramref name="markers"/> over a frame <see cref="Render"/> drew with the same view: each a dot in its colour with a dark outline, on top of the
    /// object (markers inside a point cloud would otherwise hide behind its points).
    /// </summary>
    /// <param name="pixels">The rendered frame.</param>
    /// <param name="width">Width in pixels.</param>
    /// <param name="height">Height in pixels.</param>
    /// <param name="yaw">The frame's yaw.</param>
    /// <param name="pitch">The frame's pitch.</param>
    /// <param name="zoom">The frame's zoom.</param>
    /// <param name="markers">The points in the object's frame.</param>
    public void RenderMarkers(Span<uint> pixels, int width, int height, float yaw, float pitch, float zoom, IReadOnlyList<MeshMarker> markers)
    {
        if (width <= 0 || height <= 0)
        {
            return;
        }

        var rotation = Rotation(yaw, pitch);
        int size = Math.Max(5, (int)MathF.Round(MathF.Min(width, height) / 70f));
        foreach (var marker in markers)
        {
            var p = Project(marker.Position, rotation, width, height, zoom);
            if (p.Z <= 0.05f)
            {
                continue;
            }

            Fill(pixels, width, height, (int)p.X, (int)p.Y, size + 2, 0xFF000000u);
            Fill(pixels, width, height, (int)p.X, (int)p.Y, size, 0xFF000000u | marker.Color);
        }
    }

    private static Matrix4x4 Rotation(float yaw, float pitch) => Matrix4x4.CreateRotationY(yaw) * Matrix4x4.CreateRotationX(pitch);

    // Screen x, y and the distance from the camera of an object point.
    private Vector3 Project(Vector3 position, Matrix4x4 rotation, int width, int height, float zoom)
    {
        const float distance = 3.2f;   // camera distance in bounding radii: a mild perspective
        float focal = MathF.Min(width, height) / 2f * distance * 0.92f * zoom;
        var p = Vector3.Transform((position - _center) / _radius, rotation);
        float z = distance - p.Z;   // the camera looks down -Z from +Z
        float inv = z > 0.05f ? 1 / z : 20;
        return new Vector3((width / 2f) + (p.X * focal * inv), (height / 2f) - (p.Y * focal * inv), z);
    }

    private static void Fill(Span<uint> pixels, int width, int height, int cx, int cy, int size, uint color)
    {
        int x0 = cx - (size / 2);
        int y0 = cy - (size / 2);
        for (int y = Math.Max(0, y0); y < Math.Min(height, y0 + size); y++)
        {
            for (int x = Math.Max(0, x0); x < Math.Min(width, x0 + size); x++)
            {
                pixels[(y * width) + x] = color;
            }
        }
    }

    private static void Splat(Span<uint> pixels, Span<float> depth, int width, int height, Vector3 p, Vector3 color, int size)
    {
        int x0 = (int)p.X - (size / 2);
        int y0 = (int)p.Y - (size / 2);
        uint packed = Pack(color);
        for (int y = Math.Max(0, y0); y < Math.Min(height, y0 + size); y++)
        {
            for (int x = Math.Max(0, x0); x < Math.Min(width, x0 + size); x++)
            {
                int at = (y * width) + x;
                if (p.Z < depth[at])
                {
                    depth[at] = p.Z;
                    pixels[at] = packed;
                }
            }
        }
    }

    private static void Triangle(Span<uint> pixels, Span<float> depth, int width, int height, Vector3 a, Vector3 b, Vector3 c, Vector3 ca, Vector3 cb, Vector3 cc)
    {
        float area = ((b.X - a.X) * (c.Y - a.Y)) - ((b.Y - a.Y) * (c.X - a.X));
        if (MathF.Abs(area) < 1e-6f)
        {
            return;
        }

        int minX = Math.Max(0, (int)MathF.Floor(MathF.Min(a.X, MathF.Min(b.X, c.X))));
        int maxX = Math.Min(width - 1, (int)MathF.Ceiling(MathF.Max(a.X, MathF.Max(b.X, c.X))));
        int minY = Math.Max(0, (int)MathF.Floor(MathF.Min(a.Y, MathF.Min(b.Y, c.Y))));
        int maxY = Math.Min(height - 1, (int)MathF.Ceiling(MathF.Max(a.Y, MathF.Max(b.Y, c.Y))));
        if (minX > maxX || minY > maxY)
        {
            return;
        }

        float inv = 1 / area;
        for (int y = minY; y <= maxY; y++)
        {
            float py = y + 0.5f;
            for (int x = minX; x <= maxX; x++)
            {
                float px = x + 0.5f;
                float w0 = (((b.X - px) * (c.Y - py)) - ((b.Y - py) * (c.X - px))) * inv;
                float w1 = (((c.X - px) * (a.Y - py)) - ((c.Y - py) * (a.X - px))) * inv;
                float w2 = 1 - w0 - w1;
                if (w0 < 0 || w1 < 0 || w2 < 0)
                {
                    continue;
                }

                float z = (w0 * a.Z) + (w1 * b.Z) + (w2 * c.Z);
                int at = (y * width) + x;
                if (z < depth[at])
                {
                    depth[at] = z;
                    pixels[at] = Pack((ca * w0) + (cb * w1) + (cc * w2));
                }
            }
        }
    }

    private static uint Pack(Vector3 rgb)
    {
        uint r = (uint)Math.Clamp(rgb.X, 0, 255);
        uint g = (uint)Math.Clamp(rgb.Y, 0, 255);
        uint b = (uint)Math.Clamp(rgb.Z, 0, 255);
        return 0xFF000000u | (r << 16) | (g << 8) | b;
    }

    // The rasterizer keeps the normals as long as it lives, so they go into its own array rather than a pooled buffer.
    private static float[] Normals(Mesh3D mesh)
    {
        var normals = new float[mesh.Positions.Length];
        mesh.ComputeNormals(normals);
        return normals;
    }
}
