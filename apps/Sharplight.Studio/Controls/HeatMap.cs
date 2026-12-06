using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Media.Immutable;
using Avalonia.Platform;

namespace Sharplight.Studio.Controls;

/// <summary>
/// A position × letter heat map (the Bio page's per-position probabilities and substitution scores): sequence positions left to right, letters top to
/// bottom, a cell per value, an outline on each column's marked cell. It asks for the width of all its columns, so a long sequence scrolls inside a
/// horizontal <see cref="ScrollViewer"/>; the cell under the pointer is described in the tool tip. A <see cref="HeatMapData.Square"/> map (residue × residue,
/// the contact map) shrinks its cells to fit about <see cref="SquareSide"/> pixels (down to one pixel per residue), numbers both axes and draws its
/// cells through one bitmap, so a 1,000-residue map is one image instead of a million rectangles.
/// </summary>
internal sealed class HeatMap : Control
{
    /// <summary>The cells.</summary>
    public static readonly StyledProperty<HeatMapData?> DataProperty = AvaloniaProperty.Register<HeatMap, HeatMapData?>(nameof(Data));

    /// <summary>Colour of negative values (diverging maps).</summary>
    public static readonly StyledProperty<Color> LowColorProperty = AvaloniaProperty.Register<HeatMap, Color>(nameof(LowColor), Color.Parse("#EF4444"));

    /// <summary>Colour of positive values.</summary>
    public static readonly StyledProperty<Color> HighColorProperty = AvaloniaProperty.Register<HeatMap, Color>(nameof(HighColor), Color.Parse("#38BDF8"));

    /// <summary>Colour of labels, empty cells and outlines.</summary>
    public static readonly StyledProperty<IBrush?> AxisBrushProperty = AvaloniaProperty.Register<HeatMap, IBrush?>(nameof(AxisBrush));

    /// <summary>Side of a cell in device-independent pixels.</summary>
    public const double CellSize = 14;

    /// <summary>The side a square map's cells fit into (larger maps keep one pixel per residue and scroll).</summary>
    public const double SquareSide = 560;

    private const double LabelWidth = 22;
    private const double SquareLabelWidth = 34;
    private const double LabelHeight = 30;
    private const double SquareLabelHeight = 16;

    private WriteableBitmap? _bitmap;
    private HeatMapData? _bitmapData;
    private (Color Low, Color High) _bitmapColors;

    static HeatMap()
    {
        AffectsRender<HeatMap>(DataProperty, LowColorProperty, HighColorProperty, AxisBrushProperty);
        AffectsMeasure<HeatMap>(DataProperty);
    }

    /// <summary>The cells.</summary>
    public HeatMapData? Data { get => GetValue(DataProperty); set => SetValue(DataProperty, value); }

    /// <summary>Colour of negative values (diverging maps).</summary>
    public Color LowColor { get => GetValue(LowColorProperty); set => SetValue(LowColorProperty, value); }

    /// <summary>Colour of positive values.</summary>
    public Color HighColor { get => GetValue(HighColorProperty); set => SetValue(HighColorProperty, value); }

    /// <summary>Colour of labels, empty cells and outlines.</summary>
    public IBrush? AxisBrush { get => GetValue(AxisBrushProperty); set => SetValue(AxisBrushProperty, value); }

    /// <summary>
    /// The colour of <paramref name="value"/> in <paramref name="data"/>: transparent for NaN, else the low or high colour with an opacity growing with the
    /// magnitude (shrinking with it in a <see cref="HeatMapData.Reversed"/> map).
    /// </summary>
    /// <param name="data">The map.</param>
    /// <param name="value">The value.</param>
    /// <param name="low">The colour of negative values.</param>
    /// <param name="high">The colour of positive values.</param>
    internal static Color ColorOf(HeatMapData data, float value, Color low, Color high)
    {
        if (!float.IsFinite(value))
        {
            return Colors.Transparent;
        }

        float limit = data.Limit > 0 ? data.Limit : 1;
        double share = Math.Clamp(Math.Abs(value) / limit, 0, 1);
        if (data.Reversed && !data.Diverging)
        {
            share = 1 - share;
        }

        var color = data.Diverging && value < 0 ? low : high;
        return Color.FromArgb((byte)Math.Round(255 * (0.06 + (0.94 * share))), color.R, color.G, color.B);
    }

    /// <summary>The cell (row, column) at <paramref name="point"/>, or null outside the cells.</summary>
    /// <param name="data">The map.</param>
    /// <param name="point">A point in the control's coordinates.</param>
    internal static (int Row, int Column)? CellAt(HeatMapData data, Point point)
    {
        double cell = CellOf(data);
        var (left, top) = Origin(data);
        int column = (int)Math.Floor((point.X - left) / cell);
        int row = (int)Math.Floor((point.Y - top) / cell);
        return point.X < left || point.Y < top || column >= data.Columns || row >= data.Rows ? null : (row, column);
    }

    /// <summary>The side of a cell of <paramref name="data"/>: <see cref="CellSize"/>, or for a square map what fits <see cref="SquareSide"/> (1 to <see cref="CellSize"/>).</summary>
    /// <param name="data">The map.</param>
    internal static double CellOf(HeatMapData data) => data.Square ? Math.Clamp(SquareSide / Math.Max(1, data.Columns), 1, CellSize) : CellSize;

    /// <summary>The top-left corner of the cells (the labels take the space left of and above it).</summary>
    /// <param name="data">The map.</param>
    internal static (double Left, double Top) Origin(HeatMapData data) => data.Square ? (SquareLabelWidth, SquareLabelHeight) : (LabelWidth, LabelHeight);

    /// <summary>Positions between two axis numbers of a square map with cells of <paramref name="cell"/> pixels: 1, 2, 5, 10, 20, 50, … at least ~32 pixels apart.</summary>
    /// <param name="cell">The cell side.</param>
    internal static int AxisStep(double cell)
    {
        for (int scale = 1; ; scale *= 10)
        {
            foreach (int step in (ReadOnlySpan<int>)[1, 2, 5])
            {
                if (step * scale * cell >= 32)
                {
                    return step * scale;
                }
            }
        }
    }

    /// <inheritdoc/>
    protected override Size MeasureOverride(Size availableSize)
    {
        if (Data is not { } data)
        {
            return new Size(0, 0);
        }

        double cell = CellOf(data);
        var (left, top) = Origin(data);
        return new Size(left + (data.Columns * cell) + 4, top + (data.Rows * cell) + 4);
    }

    /// <inheritdoc/>
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        string? tip = null;
        if (Data is { } data && CellAt(data, e.GetPosition(this)) is var (row, column))
        {
            float value = data.At(row, column);
            string cell = data.Square ? $"{data.RowLabels[row]}{row + 1} · {data.ColumnLabels[column]}{column + 1}" : $"{data.ColumnLabels[column]}{column + 1}{data.RowLabels[row]}";
            tip = cell + ": " + (float.IsFinite(value) ? value.ToString(data.Diverging ? "+0.000;-0.000;0" : "0.000", CultureInfo.InvariantCulture) : "—");
        }

        ToolTip.SetTip(this, tip);
        ToolTip.SetIsOpen(this, tip is not null);
    }

    /// <inheritdoc/>
    protected override void OnPointerExited(PointerEventArgs e)
    {
        base.OnPointerExited(e);
        ToolTip.SetIsOpen(this, false);
    }

    /// <inheritdoc/>
    public override void Render(DrawingContext context)
    {
        if (Data is not { } data)
        {
            return;
        }

        var axis = AxisBrush ?? Brushes.Gray;
        if (data.Square)
        {
            RenderSquare(context, data, axis);
            return;
        }

        var outline = new Pen(axis, 1.2);
        for (int row = 0; row < data.Rows; row++)
        {
            var label = Text(data.RowLabels[row], axis);
            context.DrawText(label, new Point(LabelWidth - label.Width - 6, LabelHeight + (row * CellSize) + ((CellSize - label.Height) / 2)));
        }

        int every = data.Columns <= 60 ? 1 : 10;
        for (int column = 0; column < data.Columns; column++)
        {
            double x = LabelWidth + (column * CellSize);
            var residue = Text(data.ColumnLabels[column], axis);
            context.DrawText(residue, new Point(x + ((CellSize - residue.Width) / 2), LabelHeight - residue.Height - 2));
            if ((column + 1) % every == 0 || column == 0)
            {
                var number = Text((column + 1).ToString(CultureInfo.InvariantCulture), axis);
                context.DrawText(number, new Point(x, 0));
            }

            for (int row = 0; row < data.Rows; row++)
            {
                var cell = new Rect(x, LabelHeight + (row * CellSize), CellSize - 1, CellSize - 1);
                float value = data.At(row, column);
                if (float.IsFinite(value))
                {
                    context.DrawRectangle(new ImmutableSolidColorBrush(ColorOf(data, value, LowColor, HighColor)), null, cell);
                }

                if (data.Marks[column] == row)
                {
                    context.DrawRectangle(null, outline, cell.Deflate(0.6));
                }
            }
        }
    }

    /// <inheritdoc/>
    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        _bitmap?.Dispose();
        _bitmap = null;
        _bitmapData = null;
    }

    private void RenderSquare(DrawingContext context, HeatMapData data, IBrush axis)
    {
        double cell = CellOf(data);
        var (left, top) = Origin(data);
        int step = AxisStep(cell);
        for (int p = 0; p < data.Columns; p++)
        {
            if (p != 0 && (p + 1) % step != 0)
            {
                continue;
            }

            var number = Text((p + 1).ToString(CultureInfo.InvariantCulture), axis);
            context.DrawText(number, new Point(left + (p * cell), 0));
            context.DrawText(number, new Point(left - number.Width - 4, top + (p * cell) + ((cell - number.Height) / 2)));
        }

        if (data.Columns == 0 || data.Rows == 0)
        {
            return;
        }

        var bitmap = SquareBitmap(data);
        var target = new Rect(left, top, data.Columns * cell, data.Rows * cell);
        using (context.PushRenderOptions(new RenderOptions { BitmapInterpolationMode = BitmapInterpolationMode.None }))
        {
            context.DrawImage(bitmap, new Rect(bitmap.Size), target);
        }

        context.DrawRectangle(null, new Pen(axis, 0.6), target.Inflate(0.5));
    }

    /// <summary>One pixel per cell (premultiplied BGRA), rebuilt when <see cref="Data"/> changes.</summary>
    private WriteableBitmap SquareBitmap(HeatMapData data)
    {
        if (_bitmap is not null && ReferenceEquals(_bitmapData, data) && _bitmapColors == (LowColor, HighColor))
        {
            return _bitmap;
        }

        _bitmap?.Dispose();
        var pixels = new int[data.Rows * data.Columns];
        for (int i = 0; i < pixels.Length; i++)
        {
            var color = ColorOf(data, data.Values[i], LowColor, HighColor);
            uint a = color.A;
            pixels[i] = (int)((a << 24) | ((uint)(color.R * a / 255) << 16) | ((uint)(color.G * a / 255) << 8) | (uint)(color.B * a / 255));
        }

        _bitmap = new WriteableBitmap(new PixelSize(data.Columns, data.Rows), new Vector(96, 96), PixelFormat.Bgra8888, AlphaFormat.Premul);
        using (var buffer = _bitmap.Lock())
        {
            for (int row = 0; row < data.Rows; row++)
            {
                System.Runtime.InteropServices.Marshal.Copy(pixels, row * data.Columns, buffer.Address + (row * buffer.RowBytes), data.Columns);
            }
        }

        _bitmapData = data;
        _bitmapColors = (LowColor, HighColor);
        return _bitmap;
    }

    private static FormattedText Text(string text, IBrush brush)
        => new(text, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Typeface.Default, 10, brush);
}
