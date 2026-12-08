using System.Numerics;
using Avalonia;

namespace Sharplight.Studio.Controls;

/// <summary>
/// The geometry of a <see cref="StructureView"/>: the Cα trace centred on its centroid, turned by a yaw / pitch rotation and projected orthographically
/// into a view, the structure's radius fitting about 45 % of the view's shorter side at zoom 1. <see cref="Project"/> returns the bonds back to front, so
/// drawing them in order hides the far ones behind the near ones (a painter's algorithm).
/// </summary>
internal sealed class StructureProjection
{
    /// <summary>The share of the view's shorter side the structure's radius takes at zoom 1.</summary>
    private const double FitShare = 0.45;

    private readonly Vector3[] _points;

    /// <param name="positions">The Cα coordinates in Å, x y z per residue.</param>
    public StructureProjection(ReadOnlySpan<float> positions)
    {
        _points = new Vector3[positions.Length / 3];
        var centroid = Vector3.Zero;
        for (int i = 0; i < _points.Length; i++)
        {
            _points[i] = new Vector3(positions[3 * i], positions[(3 * i) + 1], positions[(3 * i) + 2]);
            centroid += _points[i];
        }

        if (_points.Length > 0)
        {
            centroid /= _points.Length;
        }

        float radius = 0;
        for (int i = 0; i < _points.Length; i++)
        {
            _points[i] -= centroid;
            radius = MathF.Max(radius, _points[i].Length());
        }

        Radius = MathF.Max(radius, 1);
    }

    /// <summary>Number of residues.</summary>
    public int Count => _points.Length;

    /// <summary>The largest distance of a residue from the centroid in Å (at least 1).</summary>
    public float Radius { get; }

    /// <summary>
    /// <paramref name="positions"/> turned onto their principal axes: the direction of the largest spread becomes x, the next y (the view's default
    /// orientation then shows the structure's longest extent across the screen instead of along the line of sight). The centroid stays where it is.
    /// </summary>
    /// <param name="positions">The coordinates, x y z per point.</param>
    public static float[] AlignToPrincipalAxes(ReadOnlySpan<float> positions)
    {
        int count = positions.Length / 3;
        var points = new Vector3[count];
        var centroid = Vector3.Zero;
        for (int i = 0; i < count; i++)
        {
            points[i] = new Vector3(positions[3 * i], positions[(3 * i) + 1], positions[(3 * i) + 2]);
            centroid += points[i];
        }

        centroid /= Math.Max(1, count);
        var covariance = default(Matrix4x4);
        foreach (var point in points)
        {
            var d = point - centroid;
            covariance.M11 += d.X * d.X;
            covariance.M12 += d.X * d.Y;
            covariance.M13 += d.X * d.Z;
            covariance.M22 += d.Y * d.Y;
            covariance.M23 += d.Y * d.Z;
            covariance.M33 += d.Z * d.Z;
        }

        covariance.M21 = covariance.M12;
        covariance.M31 = covariance.M13;
        covariance.M32 = covariance.M23;
        var first = DominantAxis(covariance, Vector3.Normalize(new Vector3(1, 0.7f, 0.4f)), null);
        var second = DominantAxis(covariance, Vector3.UnitY, first);
        var third = Vector3.Cross(first, second);
        var aligned = new float[count * 3];
        for (int i = 0; i < count; i++)
        {
            var d = points[i] - centroid;
            aligned[3 * i] = centroid.X + Vector3.Dot(d, first);
            aligned[(3 * i) + 1] = centroid.Y + Vector3.Dot(d, second);
            aligned[(3 * i) + 2] = centroid.Z + Vector3.Dot(d, third);
        }

        return aligned;
    }

    /// <summary>The covariance's dominant eigenvector (power iteration), orthogonal to <paramref name="orthogonalTo"/> when given.</summary>
    private static Vector3 DominantAxis(Matrix4x4 covariance, Vector3 start, Vector3? orthogonalTo)
    {
        var axis = start;
        for (int iteration = 0; iteration < 64; iteration++)
        {
            if (orthogonalTo is { } other)
            {
                axis -= Vector3.Dot(axis, other) * other;
            }

            var next = Vector3.TransformNormal(axis, covariance);
            if (orthogonalTo is { } fixedAxis)
            {
                next -= Vector3.Dot(next, fixedAxis) * fixedAxis;
            }

            if (next.LengthSquared() < 1e-12f)
            {
                break;
            }

            axis = Vector3.Normalize(next);
        }

        if (orthogonalTo is { } orthogonal && MathF.Abs(Vector3.Dot(axis, orthogonal)) > 0.99f)
        {
            // A degenerate spread (a straight line): any perpendicular direction.
            axis = Vector3.Cross(orthogonal, MathF.Abs(orthogonal.X) < 0.9f ? Vector3.UnitX : Vector3.UnitY);
        }

        return Vector3.Normalize(axis);
    }

    /// <summary>The rotation of a view turned by <paramref name="yawDegrees"/> around the vertical axis, then tilted by <paramref name="pitchDegrees"/>.</summary>
    /// <param name="yawDegrees">The turn around the vertical (y) axis.</param>
    /// <param name="pitchDegrees">The tilt around the horizontal (x) axis.</param>
    public static Matrix4x4 Rotation(double yawDegrees, double pitchDegrees)
        => Matrix4x4.CreateRotationY((float)(yawDegrees * Math.PI / 180)) * Matrix4x4.CreateRotationX((float)(pitchDegrees * Math.PI / 180));

    /// <summary>Pixels per Å in a view of <paramref name="view"/> at <paramref name="zoom"/>.</summary>
    /// <param name="view">The view size.</param>
    /// <param name="zoom">The zoom (1 fits the structure).</param>
    public double Scale(Size view, double zoom) => zoom * FitShare * Math.Min(view.Width, view.Height) / Radius;

    /// <summary>Residue <paramref name="index"/> on the screen and its depth (larger is nearer the viewer).</summary>
    /// <param name="index">The 0-based residue.</param>
    /// <param name="rotation">The view rotation (<see cref="Rotation"/>).</param>
    /// <param name="view">The view size.</param>
    /// <param name="zoom">The zoom.</param>
    public (Point Point, double Depth) ProjectResidue(int index, Matrix4x4 rotation, Size view, double zoom)
    {
        var turned = Vector3.Transform(_points[index], rotation);
        double scale = Scale(view, zoom);
        return (new Point((view.Width / 2) + (turned.X * scale), (view.Height / 2) - (turned.Y * scale)), turned.Z);
    }

    /// <summary>The bonds between consecutive residues on the screen, sorted back to front (by mean depth, ties in residue order).</summary>
    /// <param name="rotation">The view rotation (<see cref="Rotation"/>).</param>
    /// <param name="view">The view size.</param>
    /// <param name="zoom">The zoom.</param>
    public StructureSegment[] Project(Matrix4x4 rotation, Size view, double zoom)
    {
        if (_points.Length < 2)
        {
            return [];
        }

        var projected = new (Point Point, double Depth)[_points.Length];
        for (int i = 0; i < _points.Length; i++)
        {
            projected[i] = ProjectResidue(i, rotation, view, zoom);
        }

        var segments = new StructureSegment[_points.Length - 1];
        for (int i = 0; i < segments.Length; i++)
        {
            segments[i] = new StructureSegment(i, projected[i].Point, projected[i + 1].Point, (projected[i].Depth + projected[i + 1].Depth) / 2);
        }

        Array.Sort(segments, static (a, b) => a.Depth != b.Depth ? a.Depth.CompareTo(b.Depth) : a.Index.CompareTo(b.Index));
        return segments;
    }

    /// <summary>The residue nearest the viewer among those within <paramref name="radius"/> pixels of <paramref name="at"/>, or null.</summary>
    /// <param name="at">A point in the view.</param>
    /// <param name="radius">The largest distance in pixels.</param>
    /// <param name="rotation">The view rotation.</param>
    /// <param name="view">The view size.</param>
    /// <param name="zoom">The zoom.</param>
    public int? ResidueAt(Point at, double radius, Matrix4x4 rotation, Size view, double zoom)
    {
        int? best = null;
        double bestDepth = double.NegativeInfinity;
        for (int i = 0; i < _points.Length; i++)
        {
            var (point, depth) = ProjectResidue(i, rotation, view, zoom);
            var offset = point - at;
            if ((offset.X * offset.X) + (offset.Y * offset.Y) <= radius * radius && depth > bestDepth)
            {
                best = i;
                bestDepth = depth;
            }
        }

        return best;
    }
}
