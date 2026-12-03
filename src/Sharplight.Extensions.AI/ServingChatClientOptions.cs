using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Extensions.AI;

/// <summary>
/// Settings of a <see cref="ServingChatClient"/>: who the requests are charged to, which prefix-cache partition they use and the
/// defaults for options a call leaves out. The shared settings have the same names as on <see cref="SharplightChatClientOptions"/>.
/// Per call, <see cref="Microsoft.Extensions.AI.ChatOptions.AdditionalProperties"/> may override the tenant, partition, salt and priority
/// (<see cref="ServingChatClient.TenantProperty"/>, <see cref="ServingChatClient.CachePartitionProperty"/>,
/// <see cref="ServingChatClient.CacheSaltProperty"/>, <see cref="ServingChatClient.PriorityProperty"/>). A plain mutable bag; set the
/// properties before handing the object to the client (it reads them per request).
/// </summary>
public sealed class ServingChatClientOptions
{
    /// <summary>Model id reported in responses (default: the service's model name).</summary>
    public string? ModelId { get; set; }

    /// <summary>Fair-share tenant of the requests (<see cref="GenerationRequestBase.Tenant"/>), or null.</summary>
    public string? Tenant { get; set; }

    /// <summary>Prefix-cache partition of the requests (<see cref="GenerationRequestBase.CachePartition"/>), e.g. a tenant's isolation scope.</summary>
    public string? CachePartition { get; set; }

    /// <summary>Additional prefix-cache key within the partition (<see cref="GenerationRequestBase.CacheSalt"/>), or null.</summary>
    public string? CacheSalt { get; set; }

    /// <summary>Scheduling priority (higher runs first).</summary>
    public int Priority { get; set; }

    /// <summary>Sampling parameters a call leaves out.</summary>
    public SamplingOptions DefaultSampling { get; set; } = new();

    /// <summary>
    /// Generated tokens when a call names no <see cref="Microsoft.Extensions.AI.ChatOptions.MaxOutputTokens"/>; 0 (the default) = the
    /// service's default (<see cref="ModelServiceOptions.DefaultMaxTokens"/>), which may run up to the context.
    /// </summary>
    public int DefaultMaxOutputTokens { get; set; }

    /// <summary>
    /// Thinking when a call sets no <see cref="Microsoft.Extensions.AI.ChatOptions.Reasoning"/> (nor
    /// <see cref="ServingChatClient.ReasoningModelDefaultProperty"/>); null = the model's default (<see cref="ChatRequest.Reasoning"/>).
    /// </summary>
    public ChatReasoning? DefaultReasoning { get; set; }

    /// <summary>System prompt put first when the messages have no system message, or null.</summary>
    public string? DefaultSystemPrompt { get; set; }

    /// <summary>
    /// Whether a JSON response format appends its instruction to the system prompt (<see cref="Sharplight.Llm.Structured.OutputFormat.AddsPromptHint"/>;
    /// per call <see cref="ServingChatClient.ResponseFormatHintProperty"/>); null = the service's
    /// <see cref="ModelServiceOptions.ResponseFormatHint"/>. The grammar enforces the format either way.
    /// </summary>
    public bool? ResponseFormatHint { get; set; }

    /// <summary>Total time budget per request, or null.</summary>
    public TimeSpan? Timeout { get; set; }
}
