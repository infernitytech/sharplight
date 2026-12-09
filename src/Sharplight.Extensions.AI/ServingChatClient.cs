using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;
using MeaiFinishReason = Microsoft.Extensions.AI.ChatFinishReason;
using ServingFinishReason = Sharplight.Llm.Serving.FinishReason;

namespace Sharplight.Extensions.AI;

/// <summary>
/// <see cref="IChatClient"/> over a <see cref="ModelService"/> (e.g. a chat model of a <c>ModelHost</c>): calls share the engine behind the service with every
/// other request of the model, queued fairly per <see cref="ServingChatClientOptions.Tenant"/> and isolated in the prompt cache per
/// <see cref="ServingChatClientOptions.CachePartition"/> where the engine keeps one. The model's chat template, reasoning and
/// tool-call parsing apply. Text, reasoning, tool calls and tool results are mapped, images (<see cref="DataContent"/> with an image
/// media type) where the service takes image input (<see cref="ModelService.SupportsImages"/>; they are served like text) and recordings
/// (<see cref="DataContent"/> with an <c>audio/*</c> media type, WAV unless <see cref="ModelServiceOptions.AudioDecoder"/> decodes others) where it
/// takes audio input (<see cref="ModelService.SupportsAudio"/>, MiniCPM-o). Thread-safe; the
/// caller keeps ownership of the service (and of any lease that keeps it loaded).
/// </summary>
/// <example>
/// <code>
/// using var lease = await host.AcquireAsync("qwen3", HostedModelKind.Chat, ct);
/// var service = ((IChatModel)lease.As&lt;LoadedModel&gt;()).Service;
/// IChatClient client = new ServingChatClient(service, new ServingChatClientOptions { Tenant = "space-1", CachePartition = "space-1" });
/// var answer = await client.GetResponseAsync("Say hi", cancellationToken: ct);
/// </code>
/// </example>
public sealed class ServingChatClient : IChatClient
{
    /// <summary><see cref="ChatOptions.AdditionalProperties"/> key overriding the tenant of one call (a string).</summary>
    public const string TenantProperty = "sharplight.tenant";

    /// <summary><see cref="ChatOptions.AdditionalProperties"/> key overriding the prefix-cache partition of one call (a string).</summary>
    public const string CachePartitionProperty = "sharplight.cache_partition";

    /// <summary><see cref="ChatOptions.AdditionalProperties"/> key overriding the prefix-cache salt of one call (a string, see <see cref="Sharplight.Llm.Serving.GenerationRequestBase.CacheSalt"/>).</summary>
    public const string CacheSaltProperty = "sharplight.cache_salt";

    /// <summary><see cref="ChatOptions.AdditionalProperties"/> key overriding the priority of one call (an int).</summary>
    public const string PriorityProperty = "sharplight.priority";

    /// <summary>
    /// <see cref="ChatOptions.AdditionalProperties"/> key (a bool): <see langword="true"/> turns thinking on at the model's own default
    /// effort (e.g. Raon-1: high) instead of naming an effort. It applies while <see cref="ChatOptions.Reasoning"/> is unset or carries
    /// <see cref="ReasoningEffort.Medium"/> (the placeholder for clients that only understand an effort); any other effort wins.
    /// </summary>
    public const string ReasoningModelDefaultProperty = "sharplight.reasoning_model_default";

    /// <summary>
    /// <see cref="ChatOptions.AdditionalProperties"/> key (an int ≥ 0): the reasoning token budget of one call (<see cref="ChatReasoning.MaxTokens"/>,
    /// #2642). After that many reasoning tokens the engine closes the reasoning block so the answer starts, and
    /// <see cref="ChatOptions.MaxOutputTokens"/> then counts the answer only. When nothing else sets thinking it keeps the
    /// template's default (<see cref="ChatReasoning.Default"/>, #2652): it caps a model that thinks by default (Qwen3) and turns thinking on for
    /// none (Gemma 4); ignored when thinking is off. <see cref="SharplightChatClient"/> does not apply it (it has no reasoning budget).
    /// </summary>
    public const string ReasoningMaxTokensProperty = "sharplight.reasoning_max_tokens";

    /// <summary>
    /// <see cref="ChatOptions.AdditionalProperties"/> key (a bool) choosing for one call whether a JSON <see cref="ChatOptions.ResponseFormat"/>
    /// appends its instruction (<see cref="OutputFormat.PromptHint"/>) to the system prompt (see <see cref="OutputFormat.AddsPromptHint"/>).
    /// Also read by <see cref="SharplightChatClient"/>.
    /// </summary>
    public const string ResponseFormatHintProperty = "sharplight.response_format_hint";

    /// <summary>
    /// <see cref="ChatOptions.AdditionalProperties"/> key (a bool, the name vLLM and HF transformers use) continuing the last message, an unfinished
    /// assistant answer, instead of answering after it (#2281, <see cref="Sharplight.Llm.Serving.Chat.ChatRequest.ContinueFinalMessage"/>): the response
    /// is the text that follows the message's text. <see cref="SharplightChatClient"/> takes it too.
    /// </summary>
    public const string ContinueFinalMessageProperty = "continue_final_message";

    /// <summary>Whether <paramref name="options"/> ask to continue the final message (<see cref="ContinueFinalMessageProperty"/>).</summary>
    internal static bool ContinuesFinalMessage(ChatOptions? options)
        => options?.AdditionalProperties?.TryGetValue(ContinueFinalMessageProperty, out var flag) == true && flag is true;

    // Tool results go into the prompt: compact, unlike AIJsonUtilities.DefaultOptions (indented).
    private static readonly JsonSerializerOptions CompactJson = new(AIJsonUtilities.DefaultOptions) { WriteIndented = false };

    private readonly ModelService _service;
    private readonly ServingChatClientOptions _options;
    private readonly ChatClientMetadata _metadata;

    /// <summary>Creates the client.</summary>
    /// <param name="service">The serving chat service; the caller keeps ownership.</param>
    /// <param name="options">Tenant, partition and defaults, or null.</param>
    public ServingChatClient(ModelService service, ServingChatClientOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(service);
        _service = service;
        _options = options ?? new();
        _metadata = new ChatClientMetadata("sharplight", null, _options.ModelId ?? service.ModelName);
    }

    /// <summary>The service the client runs on.</summary>
    public ModelService Service => _service;

    /// <inheritdoc/>
    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in GetStreamingResponseAsync(messages, options, cancellationToken).ConfigureAwait(false))
        {
            updates.Add(update);
        }

        return updates.ToChatResponse();
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">Generation failed, timed out or was cancelled by the engine (it shut down).</exception>
    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var request = CreateRequest(messages, options);
        string id = "chatcmpl-" + Guid.NewGuid().ToString("N")[..16];
        var created = DateTimeOffset.UtcNow;
        string model = options?.ModelId ?? _metadata.DefaultModelId!;
        ChatResponseUpdate Update(IList<AIContent> contents) => new(ChatRole.Assistant, contents)
        {
            ResponseId = id,
            MessageId = id,
            CreatedAt = created,
            ModelId = model,
        };

        var run = _service.Submit(request, cancellationToken);
        await foreach (var chat in run.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (ToUpdate(chat, Update) is { } update)
            {
                yield return update;
            }
        }
    }

    /// <summary>Returns the metadata or the client itself (or the service) when assignable; null for keyed requests.</summary>
    /// <param name="serviceType">The requested type.</param>
    /// <param name="serviceKey">A key; keyed requests return null.</param>
    /// <returns>The service, or null.</returns>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        if (serviceType == typeof(ChatClientMetadata))
        {
            return _metadata;
        }

        if (serviceType.IsInstanceOfType(this))
        {
            return this;
        }

        return serviceType.IsInstanceOfType(_service) ? _service : null;
    }

    /// <summary>Nothing to release: the caller owns the service.</summary>
    public void Dispose()
    {
        // The service and its engine belong to the caller.
    }

    /// <summary>
    /// The update of one engine event, with every part the event carries (reasoning, text, tool call, usage, finish reason) so none is
    /// lost; null for events without any (e.g. logprobs only). Internal for tests.
    /// </summary>
    /// <exception cref="InvalidOperationException">The event reports an error, a timeout or a cancellation (the engine shut down).</exception>
    /// <exception cref="DeviceLostException">The event reports that the model's device was lost (the host must reload the model).</exception>
    internal static ChatResponseUpdate? ToUpdate(ChatEvent chat, Func<IList<AIContent>, ChatResponseUpdate> create)
    {
        if (chat.Failure is DeviceLostException lost)
        {
            throw lost.Again();
        }

        if (chat.Failure is not null || chat.Finish is ServingFinishReason.Error or ServingFinishReason.Timeout or ServingFinishReason.Cancelled)
        {
            throw new InvalidOperationException(chat.Failure?.Message ?? $"Generation ended with {chat.Finish}.", chat.Failure);
        }

        var contents = new List<AIContent>();
        if (!string.IsNullOrEmpty(chat.Reasoning))
        {
            contents.Add(new TextReasoningContent(chat.Reasoning));
        }

        if (!string.IsNullOrEmpty(chat.Text))
        {
            contents.Add(new TextContent(chat.Text));
        }

        if (chat.ToolCall is { } call)
        {
            contents.Add(ChatOutputContents.From(call));
        }

        if (chat.Usage is not null || chat.Finish is not null)
        {
            var usage = chat.Usage ?? default;
            contents.Add(new UsageContent(new UsageDetails
            {
                InputTokenCount = usage.PromptTokens,
                OutputTokenCount = usage.CompletionTokens,
                TotalTokenCount = usage.TotalTokens,
                CachedInputTokenCount = usage.CachedTokens,
                ReasoningTokenCount = usage.ReasoningTokens,
            }));
        }

        if (contents.Count == 0)
        {
            return null;
        }

        var update = create(contents);
        update.FinishReason = chat.Finish switch
        {
            null => null,
            ServingFinishReason.Length => MeaiFinishReason.Length,
            ServingFinishReason.ToolCalls => MeaiFinishReason.ToolCalls,
            _ => MeaiFinishReason.Stop,
        };
        return update;
    }

    /// <summary>
    /// The engine's reasoning option of a call (<see cref="ChatRequest.Reasoning"/>): models that steer by effort (Raon-1) take its effort,
    /// others only see thinking on or off; <see cref="ReasoningModelDefaultProperty"/> turns thinking on and leaves the effort to the model;
    /// null = the model's default. Internal for tests; <see cref="SharplightChatClient"/> reads a call's reasoning the same way.
    /// </summary>
    internal static ChatReasoning? Reasoning(ChatOptions? options) => Reasoning(options, null);

    /// <summary>
    /// The engine's reasoning option of a call (<see cref="Reasoning(ChatOptions?)"/>, else <paramref name="fallback"/>) with the call's
    /// <see cref="ReasoningMaxTokensProperty"/> budget.
    /// </summary>
    internal static ChatReasoning? Reasoning(ChatOptions? options, ChatReasoning? fallback)
    {
        var reasoning = Effort(options) ?? fallback;
        if (options?.AdditionalProperties?.TryGetValue(ReasoningMaxTokensProperty, out var value) != true || value is null)
        {
            return reasoning;
        }

        int budget = value switch
        {
            int i => i,
            long l when l is >= 0 and <= int.MaxValue => (int)l,
            System.Text.Json.JsonElement { ValueKind: System.Text.Json.JsonValueKind.Number } j when j.TryGetInt32(out int n) => n,
            _ => throw new ArgumentException($"The {ReasoningMaxTokensProperty} property must be an int.", nameof(options)),
        };
        if (budget < 0)
        {
            throw new ArgumentException($"The {ReasoningMaxTokensProperty} property must be 0 or more.", nameof(options));
        }

        return (reasoning ?? ChatReasoning.Default).WithMaxTokens(budget);
    }

    private static ChatReasoning? Effort(ChatOptions? options)
    {
        var effort = options?.Reasoning?.Effort;
        if (effort is null or ReasoningEffort.Medium
            && options?.AdditionalProperties?.TryGetValue(ReasoningModelDefaultProperty, out var flag) == true && flag is true)
        {
            return ChatReasoning.On;
        }

        return effort switch
        {
            null => null,
            ReasoningEffort.None => ChatReasoning.Off,
            ReasoningEffort.Low => ChatReasoning.WithEffort("low"),
            ReasoningEffort.Medium => ChatReasoning.WithEffort("medium"),
            ReasoningEffort.High => ChatReasoning.WithEffort("high"),
            ReasoningEffort.ExtraHigh => ChatReasoning.WithEffort("xhigh"),
            _ => ChatReasoning.On,
        };
    }

    /// <summary>The serving request of one call (internal for tests).</summary>
    internal ChatRequest CreateRequest(IEnumerable<ChatMessage> messages, ChatOptions? options)
    {
        var turns = messages.SelectMany(ToTurns).ToList();
        if (_options.DefaultSystemPrompt is { } system && !turns.Any(turn => turn.Role == "system"))
        {
            turns.Insert(0, new ChatTurn("system", system));
        }

        var sampling = _options.DefaultSampling with
        {
            Temperature = options?.Temperature ?? _options.DefaultSampling.Temperature,
            TopP = options?.TopP ?? _options.DefaultSampling.TopP,
            TopK = options?.TopK ?? _options.DefaultSampling.TopK,
            Seed = options?.Seed ?? _options.DefaultSampling.Seed,
            FrequencyPenalty = options?.FrequencyPenalty ?? _options.DefaultSampling.FrequencyPenalty,
            PresencePenalty = options?.PresencePenalty ?? _options.DefaultSampling.PresencePenalty,
        };
        var tools = (options?.Tools ?? []).OfType<AIFunctionDeclaration>()
            .Select(tool => new ToolSpec(tool.Name, tool.Description, tool.JsonSchema.GetRawText())).ToList();
        var toolChoice = options?.ToolMode switch
        {
            NoneChatToolMode => ToolChoice.None,
            RequiredChatToolMode { RequiredFunctionName: { } name } => ToolChoice.Function(name),
            RequiredChatToolMode => ToolChoice.Required,
            _ => ToolChoice.Auto,
        };
        return new ChatRequest
        {
            Messages = turns,
            Tools = tools,
            ToolChoice = toolChoice,
            Sampling = sampling,
            MaxTokens = options?.MaxOutputTokens ?? _options.DefaultMaxOutputTokens,
            StopStrings = [.. options?.StopSequences ?? []],
            ResponseFormat = (options?.ResponseFormat switch
            {
                ChatResponseFormatJson { Schema: { } schema } => OutputFormat.JsonSchema(schema.GetRawText()),
                ChatResponseFormatJson => OutputFormat.JsonObject,
                _ => null,
            })?.WithPromptHint(options?.AdditionalProperties?.TryGetValue(ResponseFormatHintProperty, out var hint) == true && hint is bool on ? on : _options.ResponseFormatHint),
            Tenant = Property<string>(options, TenantProperty) ?? _options.Tenant,
            CachePartition = Property<string>(options, CachePartitionProperty) ?? _options.CachePartition,
            CacheSalt = Property<string>(options, CacheSaltProperty) ?? _options.CacheSalt,
            Priority = options?.AdditionalProperties?.TryGetValue(PriorityProperty, out var priority) == true && priority is int value ? value : _options.Priority,
            Timeout = _options.Timeout,
            Reasoning = Reasoning(options, _options.DefaultReasoning),
            ContinueFinalMessage = ContinuesFinalMessage(options),
        };
    }

    private static T? Property<T>(ChatOptions? options, string key)
        where T : class
        => options?.AdditionalProperties?.TryGetValue(key, out var value) == true ? value as T : null;

    // A tool message can carry several results (parallel tool calls): each becomes its own "tool" turn, in order.
    private static IEnumerable<ChatTurn> ToTurns(ChatMessage message)
    {
        if (message.Role == ChatRole.Tool)
        {
            var results = message.Contents.OfType<FunctionResultContent>().ToList();
            if (results.Count > 0)
            {
                return results.Select(result => new ChatTurn("tool", ResultText(result.Result), ToolCallId: result.CallId));
            }
        }

        return [ToTurn(message)];
    }

    internal static ChatTurn ToTurn(ChatMessage message)
    {
        string text = string.Concat(message.Contents.OfType<TextContent>().Select(content => content.Text));
        if (message.Role == ChatRole.Tool)
        {
            return new ChatTurn("tool", text);
        }

        if (message.Role == ChatRole.Assistant)
        {
            var calls = message.Contents.OfType<FunctionCallContent>()
                .Select(call => new ToolCall(call.CallId, call.Name, JsonSerializer.Serialize(call.Arguments ?? new Dictionary<string, object?>(), AIJsonUtilities.DefaultOptions.GetTypeInfo(typeof(IDictionary<string, object?>)))))
                .ToList();
            string reasoning = string.Concat(message.Contents.OfType<TextReasoningContent>().Select(content => content.Text));
            return new ChatTurn("assistant", text, Reasoning: reasoning.Length > 0 ? reasoning : null, ToolCalls: calls.Count > 0 ? calls : null);
        }

        var media = message.Contents.OfType<DataContent>().Where(content => content.HasTopLevelMediaType("image") || content.HasTopLevelMediaType("audio")).ToList();
        string role = message.Role == ChatRole.System ? "system" : "user";
        if (media.Count == 0)
        {
            return new ChatTurn(role, text);
        }

        // Images, recordings and text in the order the message lists them.
        var parts = message.Contents
            .Select(content => content switch
            {
                DataContent data when data.HasTopLevelMediaType("image") => ChatPart.FromImage(new ImageData(data.Data, data.MediaType, null) { Detail = DetailOf(data) }),
                DataContent data when data.HasTopLevelMediaType("audio") => ChatPart.FromAudio(new AudioData(data.Data, data.MediaType)),
                TextContent t => ChatPart.FromText(t.Text),
                _ => null,
            })
            .OfType<ChatPart>()
            .ToList();
        return new ChatTurn(role, Parts: parts);
    }

    /// <summary>
    /// An image's <see cref="ImageDetail"/> (#2115) from <c>AdditionalProperties["detail"]</c>, the key Microsoft.Extensions.AI's OpenAI client reads:
    /// an <see cref="ImageDetail"/>, or <c>"low"</c> / <c>"high"</c> / <c>"auto"</c> as a string or JSON string (after a JSON round trip); anything else is
    /// <see cref="ImageDetail.Auto"/>.
    /// </summary>
    internal static ImageDetail DetailOf(AIContent content)
    {
        object? value = null;
        if (content.AdditionalProperties?.TryGetValue(ImageDetailProperty, out value) != true)
        {
            return ImageDetail.Auto;
        }

        string? text = value switch
        {
            ImageDetail detail => detail.ToString(),
            string s => s,
            JsonElement { ValueKind: JsonValueKind.String } e => e.GetString(),
            _ => null,
        };
        return Enum.TryParse<ImageDetail>(text, ignoreCase: true, out var parsed) && Enum.IsDefined(parsed) ? parsed : ImageDetail.Auto;
    }

    /// <summary>The <see cref="AIContent.AdditionalProperties"/> key of an image's detail level (<see cref="ImageDetail"/>; #2115).</summary>
    public const string ImageDetailProperty = "detail";

    private static string ResultText(object? result) => result switch
    {
        null => "",
        string text => text,
        JsonElement element => element.ValueKind == JsonValueKind.String ? element.GetString()! : element.GetRawText(),
        _ => SerializedResult(result),
    };

    // Other results as JSON (as FunctionInvokingChatClient and the OpenAI wire format carry them); types the JSON options cannot
    // describe (trimmed or AOT apps without metadata for them) fall back to their text.
    private static string SerializedResult(object result)
    {
        try
        {
            return JsonSerializer.Serialize(result, CompactJson.GetTypeInfo(result.GetType()));
        }
        catch (NotSupportedException)
        {
            return result.ToString() ?? "";
        }
    }
}
