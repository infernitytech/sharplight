namespace Sharplight.Llm;

/// <summary>Limits, sampling and stop conditions of one <see cref="Generator"/> run.</summary>
public sealed record TextGenerationOptions
{
    /// <summary>Maximum number of tokens to generate.</summary>
    public int MaxNewTokens { get; init; } = 256;
    /// <summary>Token sampling configuration.</summary>
    public SamplingOptions Sampling { get; init; } = new();
    /// <summary>Stop on end-of-generation tokens.</summary>
    public bool StopAtEog { get; init; } = true;
    /// <summary>Generation ends after the output text ends with any of these strings (the string itself is still emitted).</summary>
    public IReadOnlyList<string> StopStrings { get; init; } = [];
    /// <summary>
    /// The reasoning effort of models that steer by it (<see cref="LlmModel.ReasoningEfforts"/>, Raon-1; <c>none</c> = thinking off, which the
    /// prompt should then turn off too); null = the model's default. Ignored by other models.
    /// </summary>
    public string? ReasoningEffort { get; init; }
    /// <summary>Settings of masked-diffusion models (<see cref="LlmModel.IsDiffusion"/>); ignored by autoregressive models.</summary>
    public DiffusionOptions Diffusion { get; init; } = new();
}
