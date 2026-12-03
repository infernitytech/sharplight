using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>One message as sent to a model: the final text (documents already inlined), images and recordings.</summary>
/// <param name="Role">Author.</param>
/// <param name="Text">Text content.</param>
/// <param name="Images">Images, in order.</param>
/// <param name="Reasoning">
/// The reasoning of an earlier answer. Templates that replay earlier reasoning (Qwen3.6 and later keep it by default) render it;
/// without it they show the model an empty reasoning block for every earlier answer, which it never saw in training.
/// </param>
/// <param name="Audio">Recordings, in order (for models with <see cref="ModelCapabilities.AudioInput"/>); null for none.</param>
/// <param name="Video">Videos, in order (for models with <see cref="ModelCapabilities.VideoInput"/>); null for none.</param>
internal sealed record ChatInputMessage(ChatRole Role, string Text, IReadOnlyList<ImageContent> Images, string? Reasoning = null,
    IReadOnlyList<AudioContent>? Audio = null, IReadOnlyList<VideoContent>? Video = null)
{
    /// <summary>Recordings, in order (never null).</summary>
    public IReadOnlyList<AudioContent> Audio { get; init; } = Audio ?? [];

    /// <summary>Videos, in order (never null).</summary>
    public IReadOnlyList<VideoContent> Video { get; init; } = Video ?? [];

    /// <summary>A text-only message.</summary>
    public static ChatInputMessage FromText(ChatRole role, string text) => new(role, text, []);
}
