using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Sharplight.Studio.ViewModels.ThreeD;

namespace Sharplight.Studio.Controls;

/// <summary>
/// A picture with point markers over it (the 3D page's point tracks): the image is fitted into the control (uniform, centred) and every
/// <see cref="TrackMarker"/> is drawn as a numbered dot in its colour, faded by its opacity, a dashed ring where the model is unsure. When
/// <see cref="IsEditable"/>, presses on the picture raise <see cref="ImagePressed"/> with the position as fractions of the picture.
/// </summary>
internal sealed class TrackPointsView : Control
{
    /// <summary>The picture.</summary>
    public static readonly StyledProperty<IImage?> SourceProperty = AvaloniaProperty.Register<TrackPointsView, IImage?>(nameof(Source));

    /// <summary>The markers, in pixels of <see cref="ImageWidth"/> × <see cref="ImageHeight"/>.</summary>
    public static readonly StyledProperty<IReadOnlyList<TrackMarker>?> MarkersProperty =
        AvaloniaProperty.Register<TrackPointsView, IReadOnlyList<TrackMarker>?>(nameof(Markers));

    /// <summary>The width of the image the marker positions count in (0: the picture's own).</summary>
    public static readonly StyledProperty<int> ImageWidthProperty = AvaloniaProperty.Register<TrackPointsView, int>(nameof(ImageWidth));

    /// <summary>The height of the image the marker positions count in (0: the picture's own).</summary>
    public static readonly StyledProperty<int> ImageHeightProperty = AvaloniaProperty.Register<TrackPointsView, int>(nameof(ImageHeight));

    /// <summary>Presses raise <see cref="ImagePressed"/> and show a cross cursor.</summary>
    public static readonly StyledProperty<bool> IsEditableProperty = AvaloniaProperty.Register<TrackPointsView, bool>(nameof(IsEditable));

    private const double Radius = 6;

    static TrackPointsView()
    {
        AffectsRender<TrackPointsView>(SourceProperty, MarkersProperty, ImageWidthProperty, ImageHeightProperty);
        ClipToBoundsProperty.OverrideDefaultValue<TrackPointsView>(true);
    }

    /// <summary>The picture.</summary>
    public IImage? Source { get => GetValue(SourceProperty); set => SetValue(SourceProperty, value); }

    /// <summary>The markers.</summary>
    public IReadOnlyList<TrackMarker>? Markers { get => GetValue(MarkersProperty); set => SetValue(MarkersProperty, value); }

    /// <summary>The width the marker positions count in.</summary>
    public int ImageWidth { get => GetValue(ImageWidthProperty); set => SetValue(ImageWidthProperty, value); }

    /// <summary>The height the marker positions count in.</summary>
    public int ImageHeight { get => GetValue(ImageHeightProperty); set => SetValue(ImageHeightProperty, value); }

    /// <summary>Presses raise <see cref="ImagePressed"/>.</summary>
    public bool IsEditable { get => GetValue(IsEditableProperty); set => SetValue(IsEditableProperty, value); }

    /// <summary>A press on the picture (only when <see cref="IsEditable"/>), with the position as fractions of the picture's width and height.</summary>
    public event EventHandler<ImagePointerEventArgs>? ImagePressed;

    /// <inheritdoc/>
    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == IsEditableProperty)
        {
            Cursor = IsEditable ? new Cursor(StandardCursorType.Cross) : Cursor.Default;
        }
    }

    /// <summary>Where the picture is drawn: fitted uniformly into the control, centred.</summary>
    internal Rect PictureRect()
    {
        if (Source is not { } source || source.Size.Width <= 0 || source.Size.Height <= 0)
        {
            return default;
        }

        var bounds = Bounds.Size;
        double scale = Math.Min(bounds.Width / source.Size.Width, bounds.Height / source.Size.Height);
        double width = source.Size.Width * scale;
        double height = source.Size.Height * scale;
        return new Rect((bounds.Width - width) / 2, (bounds.Height - height) / 2, width, height);
    }

    /// <inheritdoc/>
    public override void Render(DrawingContext context)
    {
        if (Source is not { } source)
        {
            return;
        }

        var picture = PictureRect();
        context.DrawImage(source, new Rect(source.Size), picture);
        if (Markers is not { Count: > 0 } markers)
        {
            return;
        }

        // Without an explicit size the positions count in the bitmap's pixels (its Size is in device-independent units, which a DPI tag can scale).
        double imageWidth = ImageWidth > 0 ? ImageWidth : source is Bitmap bitmap ? bitmap.PixelSize.Width : source.Size.Width;
        double imageHeight = ImageHeight > 0 ? ImageHeight : source is Bitmap tall ? tall.PixelSize.Height : source.Size.Height;
        double sx = picture.Width / imageWidth;
        double sy = picture.Height / imageHeight;
        var outline = new Pen(new SolidColorBrush(Color.FromArgb(220, 0, 0, 0)), 1.5);
        bool numbers = markers.Count <= 64;
        foreach (var marker in markers)
        {
            // Marker positions count from the first pixel's centre.
            var centre = new Point(picture.X + ((marker.X + 0.5) * sx), picture.Y + ((marker.Y + 0.5) * sy));
            if (!picture.Inflate(Radius).Contains(centre))
            {
                continue;
            }

            var color = Color.FromUInt32(marker.Color);
            using var faded = context.PushOpacity(marker.Opacity);
            if (marker.Dashed)
            {
                var dashed = new Pen(new SolidColorBrush(color), 2.5, new DashStyle([1.5, 1.5], 0));
                context.DrawEllipse(null, outline, centre, Radius + 1, Radius + 1);
                context.DrawEllipse(null, dashed, centre, Radius, Radius);
            }
            else
            {
                context.DrawEllipse(new SolidColorBrush(color), outline, centre, Radius, Radius);
            }

            if (numbers)
            {
                string label = marker.Label.ToString(CultureInfo.InvariantCulture);
                var at = new Point(centre.X + Radius + 1, centre.Y - Radius - 4);
                context.DrawText(Label(label, Brushes.Black), at + new Point(1, 1));   // a shadow keeps it readable on light pictures
                context.DrawText(Label(label, Brushes.White), at);
            }
        }
    }

    private static FormattedText Label(string text, IBrush brush)
        => new(text, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Typeface.Default, 10, brush);

    /// <inheritdoc/>
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (!IsEditable)
        {
            return;
        }

        var picture = PictureRect();
        var position = e.GetPosition(this);
        if (picture.Width <= 0 || !picture.Contains(position))
        {
            return;
        }

        var properties = e.GetCurrentPoint(this).Properties;
        var fraction = new Point((position.X - picture.X) / picture.Width, (position.Y - picture.Y) / picture.Height);
        ImagePressed?.Invoke(this, new ImagePointerEventArgs(fraction, properties.IsRightButtonPressed, e.KeyModifiers));
        e.Handled = true;
    }
}
