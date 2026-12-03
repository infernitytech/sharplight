using System.Runtime.CompilerServices;
using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;
using MeaiFinishReason = Microsoft.Extensions.AI.ChatFinishReason;
using ServingFinishReason = Sharplight.Llm.Serving.Chat.ChatFinishReason;

namespace Sharplight.Extensions.AI;

/// <summary>
/// <see cref="IChatClient"/> over the batched serving engine (<see cref="ModelService"/>, e.g. a chat model of a <c>ModelHost</c>): calls
/// are continuously batched with every other request of the model, queued fairly per <see cref="ServingChatClientOptions.Tenant"/> and
/// isolated in the prefix cache per <see cref="ServingChatClientOptions.CachePartition"/>. The model's chat template, reasoning and
/// tool-call parsing apply. Text, reasoning, tool calls and tool results are mapped, images (<see cref="DataContent"/> with an image
/// media type) where the service takes image input (<see cref="ModelService.SupportsImages"/>; they are batched like text) and recordings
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

    /// <summary><see cref="ChatOptions.AdditionalProperties"/> key overriding the prefix-cache salt of one call (a string, see <see cref="Sharplight.Llm.Serving.GenerationRequest.CacheSalt"/>).</summary>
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
    /// <see cref="ChatOptions.AdditionalProperties"/> key (a bool) choosing for one call whether a JSON <see cref="ChatOptions.ResponseFormat"/>
    /// appends its instruction (<see cref="OutputFormat.PromptHint"/>) to the system prompt (see <see cref="ChatRequest.ResponseFormatHint"/>).
    /// Also read by <see cref="SharplightChatClient"/>.
    /// </summary>
    public const string ResponseFormatHintProperty = "sharplight.response_format_hint";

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

        var run = _service.StartChat(request, cancellationToken);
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

        if (chat.Error is not null || chat.Finish is ServingFinishReason.Error or ServingFinishReason.Timeout or ServingFinishReason.Cancelled)
        {
            throw new InvalidOperationException(chat.Error ?? $"Generation ended with {chat.Finish}.", chat.Failure);
        }

        var contents = new List<AIContent>();
        if (!string.IsNullOrEmpty(chat.Reasoning))
        {
            contents.Add(new TextReasoningContent(chat.Reasoning));
        }

        if (!string.IsNullOrEmpty(chat.Content))
        {
            contents.Add(new TextContent(chat.Content));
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
    /// The engine's thinking switch and effort name of a call: models that steer by effort (Raon-1) take its name, others only see the
    /// switch; <see cref="ReasoningModelDefaultProperty"/> turns thinking on and leaves the effort to the model. Internal for tests.
    /// </summary>
    internal static (bool? EnableThinking, string? ReasoningEffort) Reasoning(ChatOptions? options)
    {
        var effort = options?.Reasoning?.Effort;
        if (effort is null or ReasoningEffort.Medium
            && options?.AdditionalProperties?.TryGetValue(ReasoningModelDefaultProperty, out var flag) == true && flag is true)
        {
            return (true, null);
        }

        return (effort switch
        {
            null => null,
            ReasoningEffort.None => false,
            _ => true,
        }, effort switch
        {
            ReasoningEffort.None => "none",
            ReasoningEffort.Low => "low",
            ReasoningEffort.Medium => "medium",
            ReasoningEffort.High => "high",
            ReasoningEffort.ExtraHigh => "xhigh",
            _ => null,
        });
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
        var (mode, function) = options?.ToolMode switch
        {
            NoneChatToolMode => (ToolChoiceMode.None, (string?)null),
            RequiredChatToolMode { RequiredFunctionName: { } name } => (ToolChoiceMode.Function, name),
            RequiredChatToolMode => (ToolChoiceMode.Required, null),
            _ => (ToolChoiceMode.Auto, null),
        };
        var (thinking, effort) = Reasoning(options);
        return new ChatRequest
        {
            Messages = turns,
            Tools = tools,
            ToolChoice = mode,
            ToolChoiceFunction = function,
            Sampling = sampling,
            MaxTokens = options?.MaxOutputTokens ?? _options.DefaultMaxTokens,
            StopStrings = [.. options?.StopSequences ?? []],
            ResponseFormat = options?.ResponseFormat switch
            {
                ChatResponseFormatJson { Schema: { } schema } => OutputFormat.JsonSchema(schema.GetRawText()),
                ChatResponseFormatJson => OutputFormat.JsonObject,
                _ => null,
            },
            ResponseFormatHint = options?.AdditionalProperties?.TryGetValue(ResponseFormatHintProperty, out var hint) == true && hint is bool on ? on : _options.ResponseFormatHint,
            Tenant = Property<string>(options, TenantProperty) ?? _options.Tenant,
            CachePartition = Property<string>(options, CachePartitionProperty) ?? _options.CachePartition,
            CacheSalt = Property<string>(options, CacheSaltProperty) ?? _options.CacheSalt,
            Priority = options?.AdditionalProperties?.TryGetValue(PriorityProperty, out var priority) == true && priority is int value ? value : _options.Priority,
            Timeout = _options.Timeout,
            EnableThinking = thinking,
            ReasoningEffort = effort,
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

    private static ChatTurn ToTurn(ChatMessage message)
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
                DataContent data when data.HasTopLevelMediaType("image") => ChatPart.FromImage(new ImageData(data.Data.ToArray(), data.MediaType, null)),
                DataContent data when data.HasTopLevelMediaType("audio") => ChatPart.FromAudio(new AudioData(data.Data.ToArray(), data.MediaType)),
                TextContent t => ChatPart.FromText(t.Text),
                _ => null,
            })
            .OfType<ChatPart>()
            .ToList();
        return new ChatTurn(role, Parts: parts);
    }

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
