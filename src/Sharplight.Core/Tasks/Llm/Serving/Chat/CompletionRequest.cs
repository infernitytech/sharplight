using Sharplight.Llm.Structured;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>A plain text completion request (no chat template).</summary>
public sealed class CompletionRequest
{
    /// <summary>Prompt text (tokenized with special tokens added); ignored when <see cref="PromptTokens"/> is not empty.</summary>
    public string? Prompt { get; init; }
    /// <summary>Already tokenized prompt; empty: tokenize <see cref="Prompt"/>.</summary>
    public ReadOnlyMemory<int> PromptTokens { get; init; }
    /// <summary>How the next token is chosen.</summary>
    public SamplingParams Sampling { get; init; } = new();
    /// <summary>Maximum generated tokens; 0 uses <see cref="ModelServiceOptions.DefaultMaxTokens"/>.</summary>
    public int MaxTokens { get; init; }
    /// <summary>Generation ends when one of these appears (it is cut off).</summary>
    public IReadOnlyList<string> StopStrings { get; init; } = [];
    /// <summary>Extra token ids that end generation.</summary>
    public IReadOnlyList<int> StopTokenIds { get; init; } = [];
    /// <summary>Keep generating through end-of-generation tokens (OpenAI <c>ignore_eos</c>, for benchmarks).</summary>
    public bool IgnoreEos { get; init; }
    /// <summary>
    /// Hide control tokens the model emits from the text (vLLM's <c>skip_special_tokens</c>, default true, as llama.cpp's server; #677).
    /// Control tokens named in a stop string stay visible, so the stop string still matches. Token ids and logprobs still report all tokens.
    /// </summary>
    public bool SkipSpecialTokens { get; init; } = true;
    /// <summary>Generated tokens before end-of-generation or stop tokens may end the output (see <see cref="GenerationRequest.MinTokens"/>).</summary>
    public int MinTokens { get; init; }
    /// <summary>Denoising schedule of masked-diffusion models (see <see cref="GenerationRequest.Diffusion"/>); ignored by autoregressive models.</summary>
    public DiffusionOptions? Diffusion { get; init; }
    /// <summary>Number of independent completions.</summary>
    public int N { get; init; } = 1;
    /// <summary>Higher runs first when requests queue for a slot.</summary>
    public int Priority { get; init; }
    /// <summary>Who the request is charged to for fair queuing among equal priorities (see <see cref="GenerationRequest.Tenant"/>).</summary>
    public string? Tenant { get; init; }
    /// <summary>Isolation scope of the prefix cache (see <see cref="GenerationRequest.CachePartition"/>); null = the default partition.</summary>
    public string? CachePartition { get; init; }
    /// <summary>Additional prefix-cache key (see <see cref="GenerationRequest.CacheSalt"/>); null = none.</summary>
    public string? CacheSalt { get; init; }
    /// <summary>Total time budget (queue plus generation); null uses the engine default.</summary>
    public TimeSpan? Timeout { get; init; }
    /// <summary>Report the log-probability of every sampled token.</summary>
    public bool Logprobs { get; init; }
    /// <summary>Alternatives reported per token (with <see cref="Logprobs"/>).</summary>
    public int TopLogprobs { get; init; }
    /// <summary>Structure the completion must have, enforced with constrained decoding.</summary>
    public OutputFormat? ResponseFormat { get; init; }
}
