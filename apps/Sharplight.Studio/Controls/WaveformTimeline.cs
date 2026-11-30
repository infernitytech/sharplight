using Avalonia;
using Avalonia.Controls;
using Avalonia.Data;
using Avalonia.Input;
using Avalonia.Media;

namespace Sharplight.Studio.Controls;

/// <summary>
/// An audio player's timeline: the waveform outline with the played part highlighted and a playhead. Clicking or dragging seeks
/// (<see cref="Position"/> binds two-way); with focus, Left / Right step 5 s, Home / End jump to the ends.
/// </summary>
internal sealed class WaveformTimeline : Control
{
    /// <summary>The waveform outline: peaks in 0..1 spread evenly over the length; null or empty draws a plain track.</summary>
    public static readonly StyledProperty<IReadOnlyList<float>?> PeaksProperty = AvaloniaProperty.Register<WaveformTimeline, IReadOnlyList<float>?>(nameof(Peaks));

    /// <summary>The playback position in seconds.</summary>
    public static readonly StyledProperty<double> PositionProperty =
        AvaloniaProperty.Register<WaveformTimeline, double>(nameof(Position), defaultBindingMode: BindingMode.TwoWay);

    /// <summary>The length in seconds.</summary>
    public static readonly StyledProperty<double> DurationProperty = AvaloniaProperty.Register<WaveformTimeline, double>(nameof(Duration));

    /// <summary>Colour of the part not played yet.</summary>
    public static readonly StyledProperty<IBrush?> FillProperty = AvaloniaProperty.Register<WaveformTimeline, IBrush?>(nameof(Fill));

    /// <summary>Colour of the played part and the playhead.</summary>
    public static readonly StyledProperty<IBrush?> PlayedFillProperty = AvaloniaProperty.Register<WaveformTimeline, IBrush?>(nameof(PlayedFill));

    private const double BarWidth = 2;
    private const double BarGap = 1;
    private const double KeyStepSeconds = 5;

    private bool _dragging;

    static WaveformTimeline()
    {
        AffectsRender<WaveformTimeline>(PeaksProperty, PositionProperty, DurationProperty, FillProperty, PlayedFillProperty);
        FocusableProperty.OverrideDefaultValue<WaveformTimeline>(true);
        CursorProperty.OverrideDefaultValue<WaveformTimeline>(new Cursor(StandardCursorType.Hand));
    }

    /// <summary>The waveform outline.</summary>
    public IReadOnlyList<float>? Peaks { get => GetValue(PeaksProperty); set => SetValue(PeaksProperty, value); }

    /// <summary>The playback position in seconds.</summary>
    public double Position { get => GetValue(PositionProperty); set => SetValue(PositionProperty, value); }

    /// <summary>The length in seconds.</summary>
    public double Duration { get => GetValue(DurationProperty); set => SetValue(DurationProperty, value); }

    /// <summary>Colour of the part not played yet.</summary>
    public IBrush? Fill { get => GetValue(FillProperty); set => SetValue(FillProperty, value); }

    /// <summary>Colour of the played part and the playhead.</summary>
    public IBrush? PlayedFill { get => GetValue(PlayedFillProperty); set => SetValue(PlayedFillProperty, value); }

    /// <inheritdoc/>
    public override void Render(DrawingContext context)
    {
        double width = Bounds.Width;
        double height = Bounds.Height;
        if (width <= 0 || height <= 0)
        {
            return;
        }

        context.FillRectangle(Brushes.Transparent, new Rect(0, 0, width, height));
        var fill = Fill ?? Brushes.Gray;
        var played = PlayedFill ?? Brushes.MediumPurple;
        double playedX = Duration > 0 ? Math.Clamp(Position / Duration, 0, 1) * width : 0;
        double middle = height / 2;
        var peaks = Peaks;
        if (peaks is null || peaks.Count == 0)
        {
            context.FillRectangle(fill, new Rect(0, middle - 1.5, width, 3), 1.5f);
            context.FillRectangle(played, new Rect(0, middle - 1.5, playedX, 3), 1.5f);
        }
        else
        {
            int bars = Math.Max(1, (int)((width + BarGap) / (BarWidth + BarGap)));
            for (int bar = 0; bar < bars; bar++)
            {
                int first = (int)((long)peaks.Count * bar / bars);
                int end = Math.Max(first + 1, (int)((long)peaks.Count * (bar + 1) / bars));
                float peak = 0;
                for (int i = first; i < end && i < peaks.Count; i++)
                {
                    peak = Math.Max(peak, peaks[i]);
                }

                double x = bar * (BarWidth + BarGap);
                double barHeight = Math.Max(2, peak * (height - 2));
                context.FillRectangle(x + (BarWidth / 2) <= playedX ? played : fill, new Rect(x, middle - (barHeight / 2), BarWidth, barHeight), 1);
            }
        }

        if (Duration > 0)
        {
            context.FillRectangle(played, new Rect(Math.Clamp(playedX - 1, 0, Math.Max(0, width - 2)), 0, 2, height), 1);
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerPressed(PointerPressedEventArgs e)
    {
        base.OnPointerPressed(e);
        if (!e.GetCurrentPoint(this).Properties.IsLeftButtonPressed || Duration <= 0)
        {
            return;
        }

        _dragging = true;
        e.Pointer.Capture(this);
        Focus();
        SeekTo(e.GetPosition(this).X);
        e.Handled = true;
    }

    /// <inheritdoc/>
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        if (_dragging)
        {
            SeekTo(e.GetPosition(this).X);
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerReleased(PointerReleasedEventArgs e)
    {
        base.OnPointerReleased(e);
        if (_dragging)
        {
            _dragging = false;
            e.Pointer.Capture(null);
            e.Handled = true;
        }
    }

    /// <inheritdoc/>
    protected override void OnPointerCaptureLost(PointerCaptureLostEventArgs e)
    {
        base.OnPointerCaptureLost(e);
        _dragging = false;
    }

    /// <inheritdoc/>
    protected override void OnKeyDown(KeyEventArgs e)
    {
        base.OnKeyDown(e);
        if (Duration <= 0)
        {
            return;
        }

        double? target = e.Key switch
        {
            Key.Left => Position - KeyStepSeconds,
            Key.Right => Position + KeyStepSeconds,
            Key.Home => 0,
            Key.End => Duration,
            _ => null,
        };
        if (target is { } seconds)
        {
            Position = Math.Clamp(seconds, 0, Duration);
            e.Handled = true;
        }
    }

    private void SeekTo(double x)
    {
        double width = Bounds.Width;
        if (width > 0)
        {
            Position = Math.Clamp(x / width, 0, 1) * Duration;
        }
    }
}
