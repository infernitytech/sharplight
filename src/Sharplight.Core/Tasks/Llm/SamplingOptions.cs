namespace Sharplight.Llm;

/// <summary>
/// How the next token is chosen, for every generation path (<see cref="TextGenerationOptions.Sampling"/>, the serving requests'
/// <see cref="Serving.GenerationRequestBase.Sampling"/>, speech models). The defaults leave the model's distribution as it is (temperature 1,
/// no top-k / top-p / min-p cut, no penalties). <see cref="Temperature"/> 0 (or <see cref="Greedy"/>) selects the most likely token.
/// </summary>
public sealed record SamplingOptions
{
    /// <summary>Softmax temperature (1 = the model's distribution); 0 (or less) selects the most likely token.</summary>
    public float Temperature { get; init; } = 1f;
    /// <summary>Keep only the K most likely tokens; 0 disables.</summary>
    public int TopK { get; init; }
    /// <summary>Nucleus sampling: keep the smallest set of tokens whose probability mass reaches this value; 1 disables.</summary>
    public float TopP { get; init; } = 1f;
    /// <summary>Drop tokens less likely than this fraction of the most likely one; 0 disables.</summary>
    public float MinP { get; init; }
    /// <summary>
    /// Multiplicative (llama.cpp style) penalty: divides positive (multiplies negative) logits of the tokens seen in the last
    /// <see cref="RepetitionWindow"/> prompt / output tokens by this factor; 1 disables.
    /// </summary>
    public float RepetitionPenalty { get; init; } = 1f;
    /// <summary>How many of the latest tokens the <see cref="RepetitionPenalty"/> looks at.</summary>
    public int RepetitionWindow { get; init; } = 256;
    /// <summary>OpenAI style: subtract a flat amount from the logit of every token already generated; 0 disables.</summary>
    public float PresencePenalty { get; init; }
    /// <summary>OpenAI style: subtract this times the number of occurrences in the generated text; 0 disables.</summary>
    public float FrequencyPenalty { get; init; }
    /// <summary>Token id to value added to that token's logit before sampling (OpenAI <c>logit_bias</c>); null = none.</summary>
    public IReadOnlyDictionary<int, float>? LogitBias { get; init; }
    /// <summary>Seed for reproducible sampling; null seeds from entropy. Seeds within the <see cref="int"/> range reproduce the runs of earlier releases.</summary>
    public long? Seed { get; init; }

    /// <summary>True when sampling is deterministic arg-max (<see cref="Temperature"/> 0 or less).</summary>
    public bool IsGreedy => Temperature <= 0;

    /// <summary>Always pick the most likely token (temperature 0).</summary>
    public static SamplingOptions Greedy { get; } = new() { Temperature = 0 };
}
