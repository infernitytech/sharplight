namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// What a chat model's own voice speaks from (<see cref="ChatSpokenAnswer"/>): the fed tokens of an answer and their final hidden states, preceded by the prompt's
/// rows when the voice needs them (<see cref="ChatSpokenAnswer.IncludesPrompt"/>, Qwen2.5-Omni's talker, #1029).
/// </summary>
/// <param name="Tokens">The tokens: the <paramref name="PromptRows"/> prompt tokens, then the fed answer tokens (every generated token except the last one sampled).</param>
/// <param name="Hidden">Their hidden states after the final norm [tokens, <paramref name="Width"/>] row-major.</param>
/// <param name="Width">The hidden width.</param>
/// <param name="PromptRows">How many of the rows are the prompt's (0 when the voice reads the answer only).</param>
internal sealed record ChatAnswerRows(int[] Tokens, float[] Hidden, int Width, int PromptRows)
{
    /// <summary>The prompt rows' rope positions [prompt rows, <see cref="PositionAxes"/>] row-major (M-RoPE: the decoder's axes), empty without the prompt.</summary>
    public int[] PromptPositions { get; init; } = [];

    /// <summary>The columns of <see cref="PromptPositions"/>.</summary>
    public int PositionAxes { get; init; } = 1;

    /// <summary>The rope position of the first generated token.</summary>
    public int NextPosition { get; init; }

    /// <summary>Per prompt row, whether media content (audio, image, video rows) fills it instead of its token; empty without the prompt.</summary>
    public bool[] MediaRows { get; init; } = [];
}
