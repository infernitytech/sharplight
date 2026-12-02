namespace Sharplight.Studio.ViewModels.ThreeD;

/// <summary>One point drawn over a view image (<see cref="Controls.TrackPointsView"/>): a track query or where a tracked point landed.</summary>
/// <param name="X">The column in pixels of the view's input image (the first pixel's centre at 0).</param>
/// <param name="Y">The row in pixels.</param>
/// <param name="Color">The colour as <c>0xAARRGGBB</c> (the query's colour, the same in every view).</param>
/// <param name="Opacity">How opaque to draw it (1, or faded for points the model thinks hidden in this view).</param>
/// <param name="Dashed">Drawn as a dashed ring: the model is not confident of the position.</param>
/// <param name="Label">The query's number (1-based).</param>
internal sealed record TrackMarker(double X, double Y, uint Color, double Opacity, bool Dashed, int Label);
