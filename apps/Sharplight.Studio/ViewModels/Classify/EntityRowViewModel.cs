using System.Globalization;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.ViewModels.Classify;

/// <summary>One line of the entity list: label (with its color), text, confidence and character range.</summary>
internal sealed class EntityRowViewModel
{
    /// <param name="entity">The entity.</param>
    /// <param name="color">The color of its label (<c>#RRGGBB</c>).</param>
    public EntityRowViewModel(ClassificationEntityRecord entity, string color)
    {
        Label = entity.Label;
        Text = entity.Text;
        Color = color;
        ScoreText = Vision.VisionRowViewModel.Percent(entity.Score);
        Range = string.Create(CultureInfo.InvariantCulture, $"{entity.Start}-{entity.End}");
    }

    /// <summary>The entity label.</summary>
    public string Label { get; }

    /// <summary>The text of the entity.</summary>
    public string Text { get; }

    /// <summary>The color of the label (<c>#RRGGBB</c>).</summary>
    public string Color { get; }

    /// <summary>The confidence as a percentage.</summary>
    public string ScoreText { get; }

    /// <summary>The character range, <c>start-end</c>.</summary>
    public string Range { get; }
}
