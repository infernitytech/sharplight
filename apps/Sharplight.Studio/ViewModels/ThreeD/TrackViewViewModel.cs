namespace Sharplight.Studio.ViewModels.ThreeD;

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
