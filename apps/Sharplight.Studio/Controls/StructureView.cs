using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Immutable;

namespace Sharplight.Studio.Controls;

/// <summary>
/// A predicted protein structure (the Bio page's Structure mode) as a Cα trace: a tube through the residues, turned onto its principal axes (the longest
/// extent across the screen) and projected by <see cref="StructureProjection"/>,
/// drawn back to front with an outline, the far side fainter, every bond coloured by its first residue's pLDDT in AlphaFold's scheme
/// (<see cref="ColorOf"/>). Drag to turn, wheel to zoom, double-click to reset; the residue under the pointer is described in the tool tip.
/// </summary>
internal sealed class StructureView : Control
{
    /// <summary>The structure.</summary>
    public static readonly StyledProperty<StructureTrace?> TraceProperty = AvaloniaProperty.Register<StructureView, StructureTrace?>(nameof(Trace));

    /// <summary>The turn around the vertical axis in degrees.</summary>
    public static readonly StyledProperty<double> YawProperty = AvaloniaProperty.Register<StructureView, double>(nameof(Yaw), DefaultYaw);

    /// <summary>The tilt in degrees (−89 to 89).</summary>
    public static readonly StyledProperty<double> PitchProperty = AvaloniaProperty.Register<StructureView, double>(nameof(Pitch), DefaultPitch, coerce: (_, value) => Math.Clamp(value, -89, 89));

    /// <summary>The zoom (1 fits the structure; 0.3 to 10).</summary>
    public static readonly StyledProperty<double> ZoomProperty = AvaloniaProperty.Register<StructureView, double>(nameof(Zoom), 1, coerce: (_, value) => Math.Clamp(value, 0.3, 10));

    /// <summary>The colour of the hint under the structure.</summary>
    public static readonly StyledProperty<IBrush?> TextBrushProperty = AvaloniaProperty.Register<StructureView, IBrush?>(nameof(TextBrush));

    /// <summary>The yaw of a new or reset view.</summary>
    public const double DefaultYaw = 20;

    /// <summary>The pitch of a new or reset view.</summary>
    public const double DefaultPitch = 15;

    /// <summary>The tube's width in Å (scaled with the zoom, kept between 3 and 14 pixels).</summary>
    private const double TubeWidth = 1.6;

    private static readonly ImmutableSolidColorBrush s_outline = new ImmutableSolidColorBrush(Color.FromArgb(200, 10, 14, 24));

    private StructureProjection? _projection;
    private Point? _drag;

    static StructureView()
    {
        AffectsRender<StructureView>(TraceProperty, YawProperty, PitchProperty, ZoomProperty, TextBrushProperty);
        FocusableProperty.OverrideDefaultValue<StructureView>(true);
    }

    /// <summary>The structure.</summary>
    public StructureTrace? Trace { get => GetValue(TraceProperty); set => SetValue(TraceProperty, value); }

    /// <summary>The turn around the vertical axis in degrees.</summary>
    public double Yaw { get => GetValue(YawProperty); set => SetValue(YawProperty, value); }

    /// <summary>The tilt in degrees.</summary>
    public double Pitch { get => GetValue(PitchProperty); set => SetValue(PitchProperty, value); }

    /// <summary>The zoom.</summary>
    public double Zoom { get => GetValue(ZoomProperty); set => SetValue(ZoomProperty, value); }

    /// <summary>The colour of the hint.</summary>
    public IBrush? TextBrush { get => GetValue(TextBrushProperty); set => SetValue(TextBrushProperty, value); }

    /// <summary>
    /// The AlphaFold colour of a pLDDT: above 90 very high (#0053D6), 70-90 confident (#65CBF3), 50-70 low (#FFDB13), below 50 very low (#FF7D45).
    /// </summary>
    /// <param name="plddt">The pLDDT (0-100).</param>
    internal static Color ColorOf(float plddt) => plddt switch
    {
        > 90 => Color.FromRgb(0x00, 0x53, 0xD6),
        > 70 => Color.FromRgb(0x65, 0xCB, 0xF3),
        > 50 => Color.FromRgb(0xFF, 0xDB, 0x13),
        _ => Color.FromRgb(0xFF, 0x7D, 0x45),
    };

    /// <summary>Back to the default view.</summary>
    public void ResetView()
    {
        Yaw = DefaultYaw;
        Pitch = DefaultPitch;
        Zoom = 1;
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
    protected override void OnPropertyChanged(AvaloniaPropertyChangedEventArgs change)
    {
        base.OnPropertyChanged(change);
        if (change.Property == TraceProperty)
        {
            _projection = Trace is { } trace ? new StructureProjection(StructureProjection.AlignToPrincipalAxes(trace.Positions)) : null;
            ResetView();
        }
    }

    /// <inheritdoc/>
    public override void Render(DrawingContext context)
    {
        var size = Bounds.Size;
        context.FillRectangle(Brushes.Transparent, new Rect(size));
        if (_projection is null || Trace is not { } trace)
        {
            return;
        }

        var rotation = StructureProjection.Rotation(Yaw, Pitch);
        var segments = _projection.Project(rotation, size, Zoom);
        double width = Math.Clamp(TubeWidth * _projection.Scale(size, Zoom), 3, 14);
        double radius = _projection.Radius;
        foreach (var segment in segments)
        {
            // Depth −radius (far) .. +radius (near): the far side fainter and thinner.
            double near = Math.Clamp((segment.Depth + radius) / (2 * radius), 0, 1);
            double thickness = width * (0.75 + (0.25 * near));
            var color = ColorOf(segment.Index < trace.Plddt.Length ? trace.Plddt[segment.Index] : 0);
            var shaded = Color.FromArgb((byte)Math.Round(255 * (0.45 + (0.55 * near))), color.R, color.G, color.B);
            context.DrawLine(new ImmutablePen(s_outline, thickness + 2, lineCap: PenLineCap.Round), segment.Start, segment.End);
            context.DrawLine(new ImmutablePen(new ImmutableSolidColorBrush(shaded), thickness, lineCap: PenLineCap.Round), segment.Start, segment.End);
        }

        var hint = new FormattedText("Drag to turn · wheel to zoom · double-click to reset", CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Typeface.Default, 11,
            TextBrush ?? Brushes.Gray);
        context.DrawText(hint, new Point(8, size.Height - hint.Height - 6));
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

        if (e.GetCurrentPoint(this).Properties.IsLeftButtonPressed && Trace is not null)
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
        var position = e.GetPosition(this);
        if (_drag is { } start)
        {
            Orbit(position.X - start.X, position.Y - start.Y);
            _drag = position;
            e.Handled = true;
            return;
        }

        string? tip = null;
        if (_projection is not null && Trace is { } trace
            && _projection.ResidueAt(position, 8, StructureProjection.Rotation(Yaw, Pitch), Bounds.Size, Zoom) is { } residue)
        {
            string letter = residue < trace.Residues.Count ? trace.Residues[residue] : "";
            float plddt = residue < trace.Plddt.Length ? trace.Plddt[residue] : float.NaN;
            tip = $"{letter}{residue + 1} · pLDDT {plddt.ToString("0.0", CultureInfo.InvariantCulture)}";
        }

        ToolTip.SetTip(this, tip);
    }

    /// <inheritdoc/>
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_drag is not null)
        {
            _drag = null;
            e.Pointer.Capture(null);
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerWheelChanged(PointerWheelEventArgs e)
    {
        base.OnPointerWheelChanged(e);
        if (Trace is not null)
        {
            Zoom *= Math.Pow(1.15, e.Delta.Y);
            e.Handled = true;
        }
    }
}
