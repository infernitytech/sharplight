namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// The layout of the prompt a spoken answer is attached to (<see cref="ChatSpokenAnswer.SetPrompt"/>), for a voice that reads the prompt's rows too
/// (<see cref="ChatSpokenAnswer.IncludesPrompt"/>, Qwen2.5-Omni's talker, #1029).
/// </summary>
/// <param name="Rows">The prompt's length in tokens.</param>
/// <param name="Positions">Its rope positions [<paramref name="Rows"/>, <paramref name="PositionAxes"/>] row-major (M-RoPE: the decoder's axes).</param>
/// <param name="PositionAxes">The columns of <paramref name="Positions"/>.</param>
/// <param name="NextPosition">The rope position of the first generated token.</param>
/// <param name="MediaRows">Per prompt row, whether media content (audio, image, video rows) fills it instead of its token.</param>
internal sealed record ChatAnswerPrompt(int Rows, int[] Positions, int PositionAxes, int NextPosition, bool[] MediaRows)
{
    /// <summary>No prompt (before <see cref="ChatSpokenAnswer.SetPrompt"/>).</summary>
    public static ChatAnswerPrompt None { get; } = new(0, [], 1, 0, []);

    /// <summary>The layout of an engine request's prompt.</summary>
    /// <param name="request">The engine request.</param>
    public static ChatAnswerPrompt Of(GenerationRequest request)
    {
        int rows = request.PromptTokens.Length;
        int axes = request.PromptPositions.IsEmpty ? 1 : Math.Max(1, request.PromptPositions.Length / rows);
        int[] positions = request.PromptPositions.IsEmpty ? [.. Enumerable.Range(0, rows)] : request.PromptPositions.ToArray();
        int next = request.NextPosition ?? (request.PromptPositions.IsEmpty ? rows : positions.Max() + 1);
        var media = new bool[rows];
        foreach (var content in request.PromptMedia)
        {
            media.AsSpan(content.Start, Math.Min(content.Content.Rows, rows - content.Start)).Fill(true);
        }

        return new ChatAnswerPrompt(rows, positions, axes, next, media);
    }

    /// <summary>The rows a voice speaks from, with this prompt's layout.</summary>
    /// <param name="tokens">The prompt's tokens, then the fed answer tokens.</param>
    /// <param name="hidden">Their hidden states [tokens, <paramref name="width"/>].</param>
    /// <param name="width">The hidden width.</param>
    public ChatAnswerRows Answer(int[] tokens, float[] hidden, int width) => new(tokens, hidden, width, Rows)
    {
        PromptPositions = Positions,
        PositionAxes = PositionAxes,
        NextPosition = NextPosition,
        MediaRows = MediaRows,
    };
}
