using System.Globalization;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Media;
using Avalonia.Media.Immutable;

namespace Sharplight.Studio.Controls;

/// <summary>
/// A position × letter heat map (the Bio page's per-position probabilities and substitution scores): sequence positions left to right, letters top to
/// bottom, a cell per value, an outline on each column's marked cell. It asks for the width of all its columns, so a long sequence scrolls inside a
/// horizontal <see cref="ScrollViewer"/>; the cell under the pointer is described in the tool tip.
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

    private const double LabelWidth = 22;
    private const double LabelHeight = 30;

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

    /// <summary>The colour of <paramref name="value"/> in <paramref name="data"/>: transparent for NaN, else the low or high colour with an opacity growing with the magnitude.</summary>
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
        var color = data.Diverging && value < 0 ? low : high;
        return Color.FromArgb((byte)Math.Round(255 * (0.06 + (0.94 * share))), color.R, color.G, color.B);
    }

    /// <summary>The cell (row, column) at <paramref name="point"/>, or null outside the cells.</summary>
    /// <param name="data">The map.</param>
    /// <param name="point">A point in the control's coordinates.</param>
    internal static (int Row, int Column)? CellAt(HeatMapData data, Point point)
    {
        int column = (int)Math.Floor((point.X - LabelWidth) / CellSize);
        int row = (int)Math.Floor((point.Y - LabelHeight) / CellSize);
        return point.X < LabelWidth || point.Y < LabelHeight || column >= data.Columns || row >= data.Rows ? null : (row, column);
    }

    /// <inheritdoc/>
    protected override Size MeasureOverride(Size availableSize)
        => Data is { } data ? new Size(LabelWidth + (data.Columns * CellSize) + 4, LabelHeight + (data.Rows * CellSize) + 4) : new Size(0, 0);

    /// <inheritdoc/>
    protected override void OnPointerMoved(PointerEventArgs e)
    {
        base.OnPointerMoved(e);
        string? tip = null;
        if (Data is { } data && CellAt(data, e.GetPosition(this)) is var (row, column))
        {
            float value = data.At(row, column);
            tip = $"{data.ColumnLabels[column]}{column + 1}{data.RowLabels[row]}: "
                + (float.IsFinite(value) ? value.ToString(data.Diverging ? "+0.000;-0.000;0" : "0.000", CultureInfo.InvariantCulture) : "—");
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

    private static FormattedText Text(string text, IBrush brush)
        => new(text, CultureInfo.InvariantCulture, FlowDirection.LeftToRight, Typeface.Default, 10, brush);
}
