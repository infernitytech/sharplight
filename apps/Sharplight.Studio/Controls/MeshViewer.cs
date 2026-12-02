using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Platform;
using Sharplight.Studio.ViewModels.ThreeD;
using Sharplight.ThreeD;

namespace Sharplight.Studio.Controls;

/// <summary>
/// The 3D viewer of the 3D page: shows a <see cref="Mesh3D"/> (triangles or points) rendered by <see cref="MeshRasterizer"/>. Drag to orbit, the wheel (or + and -)
/// zooms, the arrow keys turn it, a double click or Home resets the view. The frame is rendered on the UI thread at the screen's pixel size, at half that while
/// dragging a large mesh.
/// </summary>
internal sealed class MeshViewer : Control
{
    /// <summary>The object shown, or null.</summary>
    public static readonly StyledProperty<Mesh3D?> MeshProperty = AvaloniaProperty.Register<MeshViewer, Mesh3D?>(nameof(Mesh));

    /// <summary>Points drawn over the object (the 3D page's tracked points), or null.</summary>
    public static readonly StyledProperty<IReadOnlyList<MeshMarker>?> MarkersProperty = AvaloniaProperty.Register<MeshViewer, IReadOnlyList<MeshMarker>?>(nameof(Markers));

    /// <summary>Turn around the vertical axis, in degrees.</summary>
    public static readonly StyledProperty<double> YawProperty = AvaloniaProperty.Register<MeshViewer, double>(nameof(Yaw), DefaultYaw);

    /// <summary>Tilt toward the viewer, in degrees (−89 to 89).</summary>
    public static readonly StyledProperty<double> PitchProperty = AvaloniaProperty.Register<MeshViewer, double>(nameof(Pitch), DefaultPitch, coerce: (_, value) => Math.Clamp(value, -89, 89));

    /// <summary>Scale; 1 fits the object into the view (0.25 to 8).</summary>
    public static readonly StyledProperty<double> ZoomProperty = AvaloniaProperty.Register<MeshViewer, double>(nameof(Zoom), 1, coerce: (_, value) => Math.Clamp(value, 0.25, 8));

    /// <summary>The colour behind the object.</summary>
    public static readonly StyledProperty<IBrush?> ViewportBrushProperty = AvaloniaProperty.Register<MeshViewer, IBrush?>(nameof(ViewportBrush));

    /// <summary>The colour of the empty text and the hint.</summary>
    public static readonly StyledProperty<IBrush?> TextBrushProperty = AvaloniaProperty.Register<MeshViewer, IBrush?>(nameof(TextBrush));

    /// <summary>Text drawn when there is no object.</summary>
    public static readonly StyledProperty<string> EmptyTextProperty = AvaloniaProperty.Register<MeshViewer, string>(nameof(EmptyText), "No object yet");

    /// <summary>The yaw of a reset view: a three-quarter view from the front left.</summary>
    public const double DefaultYaw = -30;

    /// <summary>The pitch of a reset view: from slightly above.</summary>
    public const double DefaultPitch = 20;

    /// <summary>Above this many triangles or points a drag renders at half resolution.</summary>
    private const int LargeMesh = 150_000;

    private MeshRasterizer? _rasterizer;
    private WriteableBitmap? _bitmap;
    private int[] _pixels = [];
    private bool _dirty = true;
    private Point? _drag;

    static MeshViewer()
    {
        AffectsRender<MeshViewer>(MeshProperty, MarkersProperty, YawProperty, PitchProperty, ZoomProperty, ViewportBrushProperty, TextBrushProperty, EmptyTextProperty);
        FocusableProperty.OverrideDefaultValue<MeshViewer>(true);
        ClipToBoundsProperty.OverrideDefaultValue<MeshViewer>(true);
    }

    /// <summary>The object shown, or null.</summary>
    public Mesh3D? Mesh { get => GetValue(MeshProperty); set => SetValue(MeshProperty, value); }

    /// <summary>Points drawn over the object, or null.</summary>
    public IReadOnlyList<MeshMarker>? Markers { get => GetValue(MarkersProperty); set => SetValue(MarkersProperty, value); }

    /// <summary>Turn around the vertical axis, in degrees.</summary>
    public double Yaw { get => GetValue(YawProperty); set => SetValue(YawProperty, value); }

    /// <summary>Tilt toward the viewer, in degrees.</summary>
    public double Pitch { get => GetValue(PitchProperty); set => SetValue(PitchProperty, value); }

    /// <summary>Scale; 1 fits the object into the view.</summary>
    public double Zoom { get => GetValue(ZoomProperty); set => SetValue(ZoomProperty, value); }

    /// <summary>The colour behind the object.</summary>
    public IBrush? ViewportBrush { get => GetValue(ViewportBrushProperty); set => SetValue(ViewportBrushProperty, value); }

    /// <summary>The colour of the empty text and the hint.</summary>
    public IBrush? TextBrush { get => GetValue(TextBrushProperty); set => SetValue(TextBrushProperty, value); }

    /// <summary>Text drawn when there is no object.</summary>
    public string EmptyText { get => GetValue(EmptyTextProperty); set => SetValue(EmptyTextProperty, value); }

    /// <summary>Back to the default view.</summary>
    public void ResetView()
    {
        Yaw = DefaultYaw;
        Pitch = DefaultPitch;
        Zoom = 1;
    }

    /// <inheritdoc/>
    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == MeshProperty)
        {
            _rasterizer = Mesh is { } mesh ? new MeshRasterizer(mesh) : null;
            ResetView();
        }

        _dirty = true;
    }

    /// <inheritdoc/>
    public override void Render(DrawingContext context)
    {
        var bounds = new Rect(Bounds.Size);
        var background = ViewportBrush ?? Brushes.Black;
        context.FillRectangle(background, bounds);
        var text = TextBrush ?? Brushes.Gray;
        if (_rasterizer is null || Mesh is not { } mesh)
        {
            DrawText(context, EmptyText, text, 13, bounds.Center, centered: true);
            return;
        }

        double scaling = TopLevel.GetTopLevel(this)?.RenderScaling ?? 1;
        if (_drag is not null && Math.Max(mesh.TriangleCount, mesh.TriangleCount == 0 ? mesh.VertexCount : 0) > LargeMesh)
        {
            scaling /= 2;
        }

        int width = Math.Max(1, (int)Math.Round(bounds.Width * scaling));
        int height = Math.Max(1, (int)Math.Round(bounds.Height * scaling));
        if (_bitmap is null || _bitmap.PixelSize.Width != width || _bitmap.PixelSize.Height != height)
        {
            _bitmap?.Dispose();
            _bitmap = new WriteableBitmap(new PixelSize(width, height), new Vector(96, 96), PixelFormat.Bgra8888, AlphaFormat.Opaque);
            _pixels = new int[width * height];
            _dirty = true;
        }

        if (_dirty)
        {
            uint clear = background is ISolidColorBrush solid ? solid.Color.ToUInt32() | 0xFF000000u : 0xFF000000u;
            var target = System.Runtime.InteropServices.MemoryMarshal.Cast<int, uint>(_pixels.AsSpan());
            float yaw = (float)(Yaw * Math.PI / 180);
            float pitch = (float)(Pitch * Math.PI / 180);
            _rasterizer.Render(target, width, height, yaw, pitch, (float)Zoom, clear);
            if (Markers is { Count: > 0 } markers)
            {
                _rasterizer.RenderMarkers(target, width, height, yaw, pitch, (float)Zoom, markers);
            }

            using (var buffer = _bitmap.Lock())
            {
                System.Runtime.InteropServices.Marshal.Copy(_pixels, 0, buffer.Address, _pixels.Length);
            }

            _dirty = false;
        }

        context.DrawImage(_bitmap, new Rect(_bitmap.Size), bounds);
        DrawText(context, "Drag to turn · wheel to zoom · double-click to reset", text, 11, new Point(10, bounds.Height - 20), centered: false);
    }

    /// <inheritdoc/>
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        Focus();
        if (e.ClickCount == 2)
        {
            ResetView();
            e.Handled = true;
            return;
        }

        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed && Mesh is not null)
        {
            _drag = e.GetPosition(this);
            e.Pointer.Capture(this);
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (_drag is not { } start)
        {
            return;
        }

        var position = e.GetPosition(this);
        Orbit(position.X - start.X, position.Y - start.Y);
        _drag = position;
        e.Handled = true;
    }

    /// <inheritdoc/>
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_drag is not null)
        {
            _drag = null;
            e.Pointer.Capture(null);
            _dirty = true;
            InvalidateVisual();   // full resolution again
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        if (Mesh is not null)
        {
            Zoom *= Math.Pow(1.15, e.Delta.Y);
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        switch (e.Key)
        {
            case Key.Left:
                Yaw -= 10;
                break;
            case Key.Right:
                Yaw += 10;
                break;
            case Key.Up:
                Pitch -= 10;
                break;
            case Key.Down:
                Pitch += 10;
                break;
            case Key.OemPlus or Key.Add:
                Zoom *= 1.25;
                break;
            case Key.OemMinus or Key.Subtract:
                Zoom /= 1.25;
                break;
            case Key.Home:
                ResetView();
                break;
            default:
                return;
        }

        e.Handled = true;
    }

    /// <summary>Turns the view by a drag of <paramref name="dx"/>, <paramref name="dy"/> device-independent pixels (half a degree per pixel).</summary>
    /// <param name="dx">Horizontal drag: turns around the vertical axis.</param>
    /// <param name="dy">Vertical drag: tilts.</param>
    internal void Orbit(double dx, double dy)
    {
        Yaw = (Yaw + (dx * 0.5)) % 360;
        Pitch += dy * 0.5;
    }

    /// <inheritdoc/>
    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        _bitmap?.Dispose();
        _bitmap = null;
    }

    private static void DrawText(DrawingContext context, string text, IBrush brush, double size, Point at, bool centered)
    {
        var formatted = new FormattedText(text, CultureInfo.CurrentCulture, FlowDirection.LeftToRight, Typeface.Default, size, brush);
        var origin = centered ? new Point(at.X - (formatted.Width / 2), at.Y - (formatted.Height / 2)) : at;
        context.DrawText(formatted, origin);
    }
}
