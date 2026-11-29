using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Documents;
using Avalonia.Media;
using Sharplight.Studio.ViewModels.Classify;

namespace Sharplight.Studio.Views;

/// <summary>A selectable text block that shows <see cref="Segments"/>, with the entities highlighted in the color of their label (the label is the tooltip).</summary>
internal sealed class EntityTextBlock : SelectableTextBlock
{
    /// <summary>The pieces to show.</summary>
    public static readonly StyledProperty<IReadOnlyList<EntitySegment>?> SegmentsProperty =
        AvaloniaProperty.Register<EntityTextBlock, IReadOnlyList<EntitySegment>?>(nameof(Segments));

    static EntityTextBlock() => SegmentsProperty.Changed.AddClassHandler<EntityTextBlock>((block, _) => block.Rebuild());

    /// <summary>The pieces to show.</summary>
    public IReadOnlyList<EntitySegment>? Segments
    {
        get => GetValue(SegmentsProperty);
        set => SetValue(SegmentsProperty, value);
    }

    /// <inheritdoc/>
    protected override Type StyleKeyOverride => typeof(SelectableTextBlock);

    private void Rebuild()
    {
        Inlines?.Clear();
        if (Segments is null)
        {
            return;
        }

        foreach (var segment in Segments)
        {
            var run = new Run(segment.Text);
            if (segment.Color is { } color && Color.TryParse(color, out var parsed))
            {
                run.Background = new SolidColorBrush(Color.FromArgb(110, parsed.R, parsed.G, parsed.B));
                run.FontWeight = FontWeight.SemiBold;
            }

            Inlines!.Add(run);
        }
    }
}
