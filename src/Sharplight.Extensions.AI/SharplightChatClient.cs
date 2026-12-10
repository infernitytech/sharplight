using System.Runtime.CompilerServices;
using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Templating;
using ChatFinishReason = Microsoft.Extensions.AI.ChatFinishReason;
using ChatMessage = Microsoft.Extensions.AI.ChatMessage;

namespace Sharplight.Extensions.AI;

/// <summary>
/// <see cref="IChatClient"/> over a Sharplight model. Messages are rendered with the model's chat template, tool
/// definitions are passed to the template (when it supports <c>tools</c>) and tool calls in the output are parsed into
/// <see cref="FunctionCallContent"/> (wrap with <c>UseFunctionInvocation()</c> to execute them). Images (as
/// <see cref="DataContent"/>) are supported when the model has a vision tower; recordings (<c>audio/*</c> <see cref="DataContent"/>) need
/// <see cref="ServingChatClient"/> over a <see cref="Sharplight.Llm.Serving.Chat.ModelService"/> with audio input.
/// <para>
/// Thread safety: instances may be shared; whether calls run concurrently is up to the <see cref="ITextGenerationBackend"/>
/// (the backend of the <see cref="SharplightChatClient(LlmModel, SharplightChatClientOptions?, bool)"/> constructor serializes them). Dispose the
/// client to release the model when it owns it.
/// </para>
/// </summary>
/// <example>
/// <code>
/// using var services = SharplightDefaults.CreateServiceProvider();
/// var model = TaskModel.Load(services.GetRequiredService&lt;ModelLoader&gt;(), new LlmLoadOptions { ModelPath = "qwen3-4b-q4_k_m.gguf", Devices = [device] });
/// using var client = new SharplightChatClient(new LlmModel(model), ownsModel: true);
/// var response = await client.GetResponseAsync("Why is the sky blue?");
/// Console.WriteLine(response.Text);
/// </code>
/// </example>
public sealed class SharplightChatClient : IChatClient
{
    private readonly ITextGenerationBackend _backend;
    private readonly SharplightChatClientOptions _options;
    private readonly bool _ownsModel;
    private readonly ChatClientMetadata _metadata;
    private ChatTemplate? _template;

    /// <summary>Creates a client over an arbitrary backend (for example a shared serving engine).</summary>
    /// <param name="backend">Supplies the chat template and the text stream.</param>
    /// <param name="options">Client configuration; defaults when null.</param>
    /// <param name="ownsModel">Dispose the model (backend) together with the client.</param>
    public SharplightChatClient(ITextGenerationBackend backend, SharplightChatClientOptions? options = null, bool ownsModel = false)
    {
        ArgumentNullException.ThrowIfNull(backend);
        _backend = backend;
        _options = options ?? new();
        _ownsModel = ownsModel;
        _metadata = new ChatClientMetadata(TaskClientMetadataNames.Provider, null, _options.ModelId ?? backend.ModelName);
    }

    /// <summary>
    /// Wraps a loaded model, one generation at a time on an <see cref="InferenceSession"/> (a masked-diffusion model, <see cref="LlmModel.IsDiffusion"/>,
    /// denoises each reply with a <see cref="TextDiffusionGenerator"/>).
    /// </summary>
    /// <param name="model">The model.</param>
    /// <param name="options">Client configuration; defaults when null.</param>
    /// <param name="ownsModel">Dispose the model (backend) together with the client.</param>
    public SharplightChatClient(LlmModel model, SharplightChatClientOptions? options = null, bool ownsModel = false)
        : this(CreateBackend(model, ownsModel), options, ownsModel: true)
    {
    }

    private static ITextGenerationBackend CreateBackend(LlmModel model, bool ownsModel)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model.IsDiffusion ? new DiffusionGenerationBackend(model, ownsModel) : new SessionGenerationBackend(model, ownsModel);
    }

    /// <summary>The backend that runs the generations.</summary>
    public ITextGenerationBackend Backend => _backend;

    /// <summary>Runs one chat turn to completion; equivalent to folding <see cref="GetStreamingResponseAsync"/>.</summary>
    /// <exception cref="NotSupportedException">The messages contain images or content the model cannot handle.</exception>
    /// <exception cref="InvalidOperationException">The model has no chat template, or the prompt exceeds the context.</exception>
    public async Task<ChatResponse> GetResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null, CancellationToken cancellationToken = default)
    {
        var updates = new List<ChatResponseUpdate>();
        await foreach (var u in GetStreamingResponseAsync(messages, options, cancellationToken).ConfigureAwait(false))
        {
            updates.Add(u);
        }

        return updates.ToChatResponse();
    }

    /// <summary>
    /// Streams one chat turn. Text and reasoning arrive incrementally, tool calls as complete <see cref="FunctionCallContent"/>,
    /// and the last update carries <see cref="UsageContent"/> and the finish reason.
    /// </summary>
    /// <inheritdoc cref="GetResponseAsync"/>
    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(IEnumerable<ChatMessage> messages, ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var template = _template ??= CreateTemplate();
        var req = PromptBuilder.Prepare(template, messages, options, _options, _backend.SupportsImages, ReasoningMarkers.ForTemplate(_backend.ChatTemplate));
        var parser = new ChatOutputParser(CreateParserOptions(req));

        string id = "chatcmpl-" + Guid.NewGuid().ToString("N")[..16];
        var created = DateTimeOffset.UtcNow;
        string model = options?.ModelId ?? _metadata.DefaultModelId ?? _backend.ModelName;
        ChatResponseUpdate Update(IList<AIContent>? contents = null) => new(ChatRole.Assistant, contents ?? [])
        {
            ResponseId = id,
            MessageId = id,
            CreatedAt = created,
            ModelId = model,
        };

        var result = new TextGenerationBackendResult();
        var genRequest = new TextGenerationBackendRequest { Prompt = req.Prompt, Images = req.Images, Options = req.Options };
        using var cts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        try
        {
            await foreach (var piece in _backend.GenerateAsync(genRequest, result, cts.Token).ConfigureAwait(false))
            {
                var pieces = parser.Push(piece);
                if (pieces.Count > 0)
                {
                    yield return Update([.. pieces.Select(ChatOutputContents.From)]);
                }

                if (parser.Stopped)
                {
                    cts.Cancel();
                    break;
                }
            }
        }
        finally
        {
            // Decoded images own pooled pixels (#2335); the backend's generation has ended here.
            foreach (var image in req.Images)
            {
                image.Dispose();
            }
        }

        var tail = parser.Complete();
        if (tail.Count > 0)
        {
            yield return Update([.. tail.Select(ChatOutputContents.From)]);
        }

        var final = Update([new UsageContent(new UsageDetails
        {
            InputTokenCount = result.PromptTokens,
            OutputTokenCount = result.GeneratedTokens,
            TotalTokenCount = result.PromptTokens + result.GeneratedTokens,
        })]);
        final.FinishReason = parser.ToolCallCount > 0 ? ChatFinishReason.ToolCalls
            : !parser.Stopped && result.ReachedTokenLimit ? ChatFinishReason.Length : ChatFinishReason.Stop;
        yield return final;
    }

    /// <summary>The shared output parser's settings for a request: the template's reasoning style, the offered tools and the stop strings.</summary>
    private ChatOutputParserOptions CreateParserOptions(PreparedRequest request)
    {
        var formats = request.HasTools ? new IToolCallFormat[] { CreateToolCallFormat(request.Tools) } : [];
        var reasoning = ReasoningMarkers.ForTemplate(_backend.ChatTemplate);
        return new ChatOutputParserOptions
        {
            ToolCallFormats = formats,
            ToolNames = request.HasTools ? request.Tools.Names : [],
            StartsInReasoning = request.StartsInReasoning,
            ContinuesText = request.ContinuesText,
            ReasoningStart = reasoning.Start,
            ReasoningEnd = reasoning.End,
            // Gemma 4 may start a call inside its open thought channel (#703, #733).
            ToolCallsEndReasoning = reasoning.EndsAtToolCall,
            Harmony = ChatOutputParser.IsHarmonyTemplate(_backend.ChatTemplate),
            StopStrings = request.Options.StopStrings,
        };
    }

    /// <summary>
    /// The configured parsers (<see cref="SharplightChatClientOptions.ToolCallParsers"/>), or the built-in choice: <see cref="Gemma4ToolCallParser"/>
    /// for a Gemma 4 template (<see cref="ToolCallFormats.ForTemplate"/>, #733), <see cref="Phi4ToolCallParser"/> for Phi-4-mini's (#2812), otherwise the Hermes / Qwen JSON and XML parsers.
    /// </summary>
    private ToolCallParserFormat CreateToolCallFormat(ToolSchemas tools)
    {
        if (_options.ToolCallParsers is { Count: > 0 } parsers)
        {
            return new ToolCallParserFormat(parsers, tools);
        }

        IToolCallParser[] builtIn = ToolCallFormats.ForTemplate(_backend.ChatTemplate) switch
        {
            [var only] when only == ToolCallFormats.Gemma4 => [new Gemma4ToolCallParser()],
            [var only] when only == ToolCallFormats.Phi4 => [new Phi4ToolCallParser()],
            _ => [new JsonToolCallParser(), new XmlToolCallParser()],
        };
        return new ToolCallParserFormat(builtIn, tools);
    }

    private ChatTemplate CreateTemplate()
    {
        var src = _backend.ChatTemplate ?? throw new InvalidOperationException("The model has no chat template; SharplightChatClient needs one to format messages.");
        return new ChatTemplate(src, _backend.BosToken, _backend.EosToken);
    }

    /// <summary>Returns the <see cref="ChatClientMetadata"/>, the client itself or the backend when assignable to <paramref name="serviceType"/>; null for keyed requests.</summary>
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

        if (serviceType.IsInstanceOfType(_backend))
        {
            return _backend;
        }

        return null;
    }

    /// <summary>Disposes the backend (and with it the model) when the client owns it.</summary>
    public void Dispose()
    {
        if (_ownsModel)
        {
            _backend.Dispose();
        }
    }
}
