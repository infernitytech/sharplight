namespace Sharplight.Llm;

/// <summary>Limits, sampling and stop conditions of one <see cref="Generator"/> run.</summary>
public sealed record TextGenerationOptions
{
    /// <summary>Maximum number of tokens to generate.</summary>
    public int MaxTokens { get; init; } = 256;
    /// <summary>Token sampling configuration.</summary>
    public SamplingOptions Sampling { get; init; } = new();
    /// <summary>Stop on end-of-generation tokens.</summary>
    public bool StopAtEog { get; init; } = true;
    /// <summary>Generation ends after the output text ends with any of these strings (the string itself is still emitted).</summary>
    public IReadOnlyList<string> StopStrings { get; init; } = [];
    /// <summary>
    /// Hide control tokens from the text of the generated tokens (<see cref="GeneratedToken.Text"/> is empty for them; the ids still come).
    /// True by default on every generation type (vLLM's <c>skip_special_tokens</c>), so a stray control token (Gemma 4's <c>&lt;image|&gt;</c>)
    /// does not reach the user (#677); set false to see the raw output.
    /// </summary>
    public bool SkipSpecialTokens { get; init; } = true;
    /// <summary>
    /// With <see cref="SkipSpecialTokens"/>: control tokens that are rendered anyway, e.g. the markers a chat output parser reads
    /// (<see cref="Tokenizers.SpecialTokenSets.ReferencedBy"/> of the chat template and the stop strings). Null renders none.
    /// </summary>
    public IReadOnlySet<int>? KeepSpecialTokens { get; init; }
    /// <summary>
    /// The reasoning effort of models that steer by it (<see cref="LlmModel.ReasoningEfforts"/>, Raon-1; <c>none</c> = thinking off, which the
    /// prompt should then turn off too); null = the model's default. Ignored by other models.
    /// </summary>
    public string? ReasoningEffort { get; init; }
    /// <summary>Settings of masked-diffusion models (<see cref="LlmModel.IsDiffusion"/>); ignored by autoregressive models.</summary>
    public TextDiffusionOptions TextDiffusion { get; init; } = new();
}
