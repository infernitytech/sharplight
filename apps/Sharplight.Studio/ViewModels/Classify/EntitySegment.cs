namespace Sharplight.Studio.ViewModels.Classify;

/// <summary>A piece of the classified text: plain, or an entity with its label and color.</summary>
/// <param name="Text">The piece.</param>
/// <param name="Label">The entity label, or null for plain text.</param>
/// <param name="Color">The highlight color (<c>#RRGGBB</c>), or null for plain text.</param>
internal sealed record EntitySegment(string Text, string? Label, string? Color)
{
    /// <summary>The piece is an entity.</summary>
    public bool IsEntity => Label is not null;
}
