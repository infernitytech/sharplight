using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>A rendered and tokenized chat prompt; <see cref="Images"/> are the decoded images of its image placeholders, in order.</summary>
internal sealed record ChatPrompt(string Text, int[] Tokens, bool StartsInReasoning)
{
    /// <summary>The prompt ends with the text of an unfinished answer that the output continues (#2281, <see cref="ChatRequest.ContinueFinalMessage"/>).</summary>
    public bool ContinuesText { get; init; }

    /// <summary>
    /// Whether a <see cref="ChatReasoning.Default"/> budget applies (#2652): the prompt opens the reasoning block, or the template renders the
    /// same prompt with thinking turned on (it thinks by default). False when the request has no such budget.
    /// </summary>
    public bool DefaultThinks { get; init; }

    /// <summary>The images of the prompt's placeholders, in order (empty for a text prompt).</summary>
    public IReadOnlyList<RgbImage> Images { get; init; } = [];

    /// <summary>Per image of <see cref="Images"/>, the most tokens it becomes (#2115), or null for the vision encoder's compiled bound.</summary>
    public IReadOnlyList<int?> ImageTokens { get; init; } = [];

    /// <summary>The recordings of the prompt's audio placeholders, in order (empty without audio).</summary>
    public IReadOnlyList<Audio.AudioBuffer> Audio { get; init; } = [];

    /// <summary>The videos of the prompt's video placeholders, in order (empty without video).</summary>
    public IReadOnlyList<VideoClip> Videos { get; init; } = [];
}
