namespace Sharplight.Llm.Serving;

/// <summary>
/// The settings every text generation request shares (<see cref="GenerationRequest"/>, <see cref="Chat.ChatRequest"/>,
/// <see cref="Chat.CompletionRequest"/>): sampling, stop conditions, scheduling, prefix-cache scope, time limits and log-probabilities.
/// Immutable; the defaults are the same on every request type.
/// </summary>
public abstract record GenerationRequestBase
{
    /// <summary>How the next token is chosen.</summary>
    public SamplingOptions Sampling { get; init; } = new();
    /// <summary>Generation ends when one of these appears in the output; the matched string is not emitted.</summary>
    public IReadOnlyList<string> StopStrings { get; init; } = [];
    /// <summary>Extra token ids that end generation (in addition to the end-of-generation tokens when <see cref="StopAtEog"/>).</summary>
    public IReadOnlyList<int> StopTokenIds { get; init; } = [];
    /// <summary>End generation at the model's end-of-generation tokens (false = OpenAI <c>ignore_eos</c>: they are generated like any other token).</summary>
    public bool StopAtEog { get; init; } = true;
    /// <summary>
    /// Minimum generated tokens: until this many exist, end-of-generation tokens and <see cref="StopTokenIds"/> are masked out before
    /// sampling, so they cannot end the generation (stop strings still can). Capped by the token limit and the context.
    /// </summary>
    public int MinTokens { get; init; }
    /// <summary>
    /// Hide control tokens the model emits from the text (vLLM's <c>skip_special_tokens</c>; default true on every request type, as llama.cpp's
    /// server): a stray <c>&lt;image|&gt;</c> inside an answer renders as nothing (#677). The chat layer keeps the markers its output parser reads
    /// and the control tokens named in a stop string. Token ids and logprobs still report all tokens.
    /// </summary>
    public bool SkipSpecialTokens { get; init; } = true;
    /// <summary>Higher runs first; within a priority, tenants are served fairly (see <see cref="Tenant"/>), then first-come first-served.</summary>
    public int Priority { get; init; }
    /// <summary>
    /// Fair-share key (a user, an API key, an application). When requests of the same priority wait for a slot, the tenant that
    /// consumed the fewest tokens recently goes first, so one heavy client cannot starve the others. Null = a shared anonymous tenant.
    /// </summary>
    public string? Tenant { get; init; }
    /// <summary>
    /// Isolation scope of the prefix cache: a request only reuses (or shares KV blocks of) contexts left by requests with the same
    /// partition, so identical prompts of different scopes (tenants, spaces) never share cache entries, and a cache hit cannot
    /// reveal across scopes that another scope sent the same prefix (timing side channel). Null is one partition of its own (the
    /// default, single-scope behaviour).
    /// </summary>
    public string? CachePartition { get; init; }
    /// <summary>
    /// Additional prefix-cache key (vLLM's <c>cache_salt</c>): mixed into the hash of every cached KV block together with
    /// <see cref="CachePartition"/>, so only requests with the same partition and salt share cached prefixes. Null = no salt.
    /// Unlike the partition, which a host derives from authentication, a salt may come from the client (it can only narrow sharing
    /// further within the partition).
    /// </summary>
    public string? CacheSalt { get; init; }
    /// <summary>Total time budget from submission (queue + generation); null = none. Exceeding it finishes with <see cref="FinishReason.Timeout"/>.</summary>
    public TimeSpan? Timeout { get; init; }
    /// <summary>Maximum time to wait for a slot; null = none. Exceeding it finishes with <see cref="FinishReason.Timeout"/> without generating.</summary>
    public TimeSpan? QueueTimeout { get; init; }
    /// <summary>Report the log-probability of every sampled token (and <see cref="TopLogprobs"/> alternatives).</summary>
    public bool Logprobs { get; init; }
    /// <summary>Number of most likely alternatives reported per token (with <see cref="Logprobs"/>).</summary>
    public int TopLogprobs { get; init; }
    /// <summary>
    /// Masked-diffusion models (<see cref="LlmModel.IsDiffusion"/>): the denoising schedule of the generated span (null: the defaults of
    /// <see cref="TextDiffusionOptions"/>). Ignored by autoregressive models.
    /// </summary>
    public TextDiffusionOptions? TextDiffusion { get; init; }
}
