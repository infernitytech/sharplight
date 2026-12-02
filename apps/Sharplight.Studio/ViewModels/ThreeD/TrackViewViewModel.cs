using System.Globalization;
using System.Numerics;
using Sharplight.ThreeD;

namespace Sharplight.Studio.ViewModels.ThreeD;

/// <summary>One point drawn over a view image (<see cref="Controls.TrackPointsView"/>): a track query or where a tracked point landed.</summary>
/// <param name="X">The column in pixels of the view's input image (the first pixel's centre at 0).</param>
/// <param name="Y">The row in pixels.</param>
/// <param name="Color">The colour as <c>0xAARRGGBB</c> (the query's colour, the same in every view).</param>
/// <param name="Opacity">How opaque to draw it (1, or faded for points the model thinks hidden in this view).</param>
/// <param name="Dashed">Drawn as a dashed ring: the model is not confident of the position.</param>
/// <param name="Label">The query's number (1-based).</param>
internal sealed record TrackMarker(double X, double Y, uint Color, double Opacity, bool Dashed, int Label);

/// <summary>A point of the viewer's 3D overlay (<see cref="Controls.MeshViewer.Markers"/>): a tracked point unprojected into the scene.</summary>
/// <param name="Position">The position in the mesh's frame (+Y up).</param>
/// <param name="Color">The colour as <c>0xAARRGGBB</c>.</param>
internal sealed record MeshMarker(Vector3 Position, uint Color);

/// <summary>One view of the last run's tracks: the view's image with each query point drawn where the model followed it to.</summary>
internal sealed class TrackViewViewModel
{
    /// <param name="title">The view's name ("View 2 · photo.jpg").</param>
    /// <param name="preview">The view's image as PNG.</param>
    /// <param name="width">The image width in pixels.</param>
    /// <param name="height">The image height in pixels.</param>
    /// <param name="markers">The tracked points.</param>
    /// <param name="summary">One line about them ("12 of 16 visible").</param>
    public TrackViewViewModel(string title, byte[]? preview, int width, int height, IReadOnlyList<TrackMarker> markers, string summary)
    {
        Title = title;
        Preview = preview;
        Width = width;
        Height = height;
        Markers = markers;
        Summary = summary;
    }

    /// <summary>The view's name.</summary>
    public string Title { get; }

    /// <summary>The view's image as PNG.</summary>
    public byte[]? Preview { get; }

    /// <summary>The image width in pixels.</summary>
    public int Width { get; }

    /// <summary>The image height in pixels.</summary>
    public int Height { get; }

    /// <summary>The tracked points, one per query (hidden points faded, unsure ones dashed).</summary>
    public IReadOnlyList<TrackMarker> Markers { get; }

    /// <summary>How many points the model sees in this view.</summary>
    public string Summary { get; }
}

/// <summary>Colours, markers and the 3D positions of the 3D page's point tracks.</summary>
internal static class TrackDrawing
{
    /// <summary>Below this visibility a point counts as hidden in a view and is drawn faded.</summary>
    public const float VisibleThreshold = 0.5f;

    /// <summary>Below this confidence a position is drawn dashed: VGGT's tracker is chaotic there (docs/model-support.md section 42 "Tracking").</summary>
    public const float ConfidentThreshold = 0.3f;

    /// <summary>The opacity of hidden points.</summary>
    public const double HiddenOpacity = 0.3;

    /// <summary>The colour of query <paramref name="index"/>: hues a golden angle apart, so neighbours differ and any count stays distinct.</summary>
    /// <param name="index">The query (0-based).</param>
    public static uint ColorOf(int index)
    {
        double hue = (index * 137.508) % 360;
        return Hsv(hue, 0.85, 1);
    }

    /// <summary>The markers of the queries themselves, on the first view.</summary>
    /// <param name="queries">The queries in pixels of the first view's image.</param>
    public static IReadOnlyList<TrackMarker> QueryMarkers(IReadOnlyList<Vector2> queries)
        => [.. queries.Select((q, i) => new TrackMarker(q.X, q.Y, ColorOf(i), 1, false, i + 1))];

    /// <summary>The markers of one view's tracks: faded below <see cref="VisibleThreshold"/>, dashed below <see cref="ConfidentThreshold"/>.</summary>
    /// <param name="track">The view's tracks.</param>
    public static IReadOnlyList<TrackMarker> Markers(TrackedPoints track)
    {
        var positions = track.ImagePositions.Span;
        var visibility = track.Visibility.Span;
        var confidence = track.Confidence.Span;
        var markers = new TrackMarker[positions.Length];
        for (int i = 0; i < markers.Length; i++)
        {
            bool visible = i < visibility.Length && visibility[i] >= VisibleThreshold;
            bool confident = i < confidence.Length && confidence[i] >= ConfidentThreshold;
            markers[i] = new TrackMarker(positions[i].X, positions[i].Y, ColorOf(i), visible ? 1 : HiddenOpacity, !confident, i + 1);
        }

        return markers;
    }

    /// <summary>"12 of 16 visible, 3 unsure".</summary>
    /// <param name="track">The view's tracks.</param>
    public static string Summarize(TrackedPoints track)
    {
        var visibility = track.Visibility.Span;
        var confidence = track.Confidence.Span;
        int visible = 0;
        int unsure = 0;
        for (int i = 0; i < visibility.Length; i++)
        {
            if (visibility[i] >= VisibleThreshold)
            {
                visible++;
                if (i < confidence.Length && confidence[i] < ConfidentThreshold)
                {
                    unsure++;
                }
            }
        }

        return string.Create(CultureInfo.InvariantCulture, $"{visible} of {visibility.Length} visible") +
            (unsure > 0 ? string.Create(CultureInfo.InvariantCulture, $", {unsure} unsure") : "");
    }

    /// <summary>
    /// The query points in the scene: each one's position in the first view (where the queries are) unprojected with that view's depth and camera, or read from its
    /// point map when the cloud comes from the point maps, turned to the point cloud's +Y-up frame. Points without a finite position are left out.
    /// </summary>
    /// <param name="reconstruction">The reconstruction with its tracks.</param>
    /// <param name="source">Where the point cloud's positions came from.</param>
    public static IReadOnlyList<MeshMarker> ScenePoints(SceneReconstruction reconstruction, ReconstructionPointSource source)
    {
        if (reconstruction.Tracks is not { Count: > 0 } tracks || reconstruction.Views.Count == 0)
        {
            return [];
        }

        var view = reconstruction.Views[0];
        var positions = tracks[0].Positions.Span;
        var markers = new List<MeshMarker>(positions.Length);
        for (int i = 0; i < positions.Length; i++)
        {
            int u = (int)MathF.Round(positions[i].X);
            int v = (int)MathF.Round(positions[i].Y);
            if (u < 0 || v < 0 || u >= view.Width || v >= view.Height)
            {
                continue;
            }

            int at = (v * view.Width) + u;
            Vector3 p = source == ReconstructionPointSource.PointMap
                ? new(view.WorldPoints[3 * at], view.WorldPoints[(3 * at) + 1], view.WorldPoints[(3 * at) + 2])
                : view.Camera.Unproject(u, v, view.Depth[at]);
            if (float.IsFinite(p.X) && float.IsFinite(p.Y) && float.IsFinite(p.Z))
            {
                markers.Add(new MeshMarker(new Vector3(p.X, -p.Y, -p.Z), ColorOf(i)));
            }
        }

        return markers;
    }

    /// <summary>Evenly spread query points: the centres of a <paramref name="side"/> × <paramref name="side"/> grid of cells over the image.</summary>
    /// <param name="width">The image width.</param>
    /// <param name="height">The image height.</param>
    /// <param name="side">Cells per side.</param>
    public static IReadOnlyList<Vector2> Grid(int width, int height, int side)
    {
        var points = new Vector2[side * side];
        for (int row = 0; row < side; row++)
        {
            for (int column = 0; column < side; column++)
            {
                // Cell centres in pixel-centre coordinates (the first pixel's centre at 0).
                points[(row * side) + column] = new Vector2((float)(((column + 0.5) * width / side) - 0.5), (float)(((row + 0.5) * height / side) - 0.5));
            }
        }

        return points;
    }

    private static uint Hsv(double hue, double saturation, double value)
    {
        double c = value * saturation;
        double x = c * (1 - Math.Abs((hue / 60 % 2) - 1));
        double m = value - c;
        var (r, g, b) = (int)(hue / 60) switch
        {
            0 => (c, x, 0.0),
            1 => (x, c, 0.0),
            2 => (0.0, c, x),
            3 => (0.0, x, c),
            4 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        static uint Channel(double v) => (uint)Math.Clamp(Math.Round(v * 255), 0, 255);
        return 0xFF000000u | (Channel(r + m) << 16) | (Channel(g + m) << 8) | Channel(b + m);
    }
}
