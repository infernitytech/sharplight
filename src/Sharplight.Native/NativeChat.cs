using System.Text;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>Turns <c>sharplight_chat_request</c> into a <see cref="ChatRequest"/> and runs it on a model's <see cref="ModelService"/>.</summary>
internal static unsafe class NativeChat
{
    /// <summary>Generated tokens when the request gives no <c>max_tokens</c> (documented in sharplight.h).</summary>
    public const int DefaultMaxTokens = 1024;

    private const uint Seed = 1;
    private const uint JsonObject = 2;
    private const uint NoSchemaHint = 4;
    private const uint Thinking = 8;
    private const uint KnownFlags = Seed | JsonObject | NoSchemaHint | Thinking;

    /// <summary>More messages than this can only be a garbage count.</summary>
    private const nuint MaxMessages = 1 << 20;

    /// <summary>Checks every value of <paramref name="read"/> and builds the request.</summary>
    /// <param name="read">The host's struct.</param>
    /// <param name="warmUp">For <c>sharplight_model_warm_up</c>: sampling fields are not read.</param>
    public static ChatRequest Build(in NativeChatRequest read, bool warmUp)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("request.reserved is not 0.");
        }

        if ((read.Flags & ~KnownFlags) != 0)
        {
            throw NativeApiException.InvalidArgument($"request.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.MessageCount == 0 || read.Messages == null)
        {
            throw NativeApiException.InvalidArgument("request.messages is empty: a request needs at least one message.");
        }

        if (read.MessageCount > MaxMessages)
        {
            throw NativeApiException.InvalidArgument($"request.message_count {read.MessageCount} is not valid.");
        }

        var messages = new ChatTurn[(int)read.MessageCount];
        for (int i = 0; i < messages.Length; i++)
        {
            string role = Utf8.Read(read.Messages[i].Role, $"request.messages[{i}].role") ?? throw NativeApiException.InvalidArgument($"request.messages[{i}].role is NULL.");
            string content = Utf8.Read(read.Messages[i].Content, $"request.messages[{i}].content") ?? throw NativeApiException.InvalidArgument($"request.messages[{i}].content is NULL.");
            if (role.Length == 0)
            {
                throw NativeApiException.InvalidArgument($"request.messages[{i}].role is empty.");
            }

            messages[i] = new ChatTurn(role, content);
        }

        var schema = Utf8.Read(read.JsonSchema, "request.json_schema");
        bool jsonObject = (read.Flags & JsonObject) != 0;
        if (schema is not null && jsonObject)
        {
            throw NativeApiException.InvalidArgument("request.json_schema and SHARPLIGHT_CHAT_JSON_OBJECT exclude each other.");
        }

        if (schema is not null && string.IsNullOrWhiteSpace(schema))
        {
            throw NativeApiException.InvalidArgument("request.json_schema is empty.");
        }

        var sampling = warmUp ? new SamplingOptions() : Sampling(read);
        if (!warmUp && read.MaxTokens < 0)
        {
            throw NativeApiException.InvalidArgument("request.max_tokens must not be negative.");
        }

        return new ChatRequest
        {
            Messages = messages,
            ResponseFormat = (schema is not null ? OutputFormat.JsonSchema(schema) : jsonObject ? OutputFormat.JsonObject : null)?.WithPromptHint((read.Flags & NoSchemaHint) != 0 ? false : null),
            // Reasoning is off unless asked for: the template's enable_thinking, and "none" for models that steer by effort.
            Reasoning = (read.Flags & Thinking) != 0 ? ChatReasoning.On : ChatReasoning.Off,
            Sampling = sampling,
            MaxTokens = read.MaxTokens > 0 ? read.MaxTokens : DefaultMaxTokens,
            Timeout = read.TimeoutMs > 0 ? TimeSpan.FromMilliseconds(read.TimeoutMs) : null,
        };
    }

    private static SamplingOptions Sampling(in NativeChatRequest read)
    {
        if (!(read.Temperature >= 0) || float.IsInfinity(read.Temperature))
        {
            throw NativeApiException.InvalidArgument($"request.temperature {read.Temperature} is not valid (0 = greedy, 1 = the model's distribution).");
        }

        if (!(read.TopP is >= 0 and <= 1))
        {
            throw NativeApiException.InvalidArgument($"request.top_p {read.TopP} is not in 0..1.");
        }

        if (read.TopK < 0)
        {
            throw NativeApiException.InvalidArgument("request.top_k must not be negative.");
        }

        if (!(read.MinP is >= 0 and <= 1))
        {
            throw NativeApiException.InvalidArgument($"request.min_p {read.MinP} is not in 0..1.");
        }

        if (!(read.RepetitionPenalty >= 0) || float.IsInfinity(read.RepetitionPenalty))
        {
            throw NativeApiException.InvalidArgument($"request.repetition_penalty {read.RepetitionPenalty} is not valid.");
        }

        return new SamplingOptions
        {
            Temperature = read.Temperature,
            TopP = read.TopP > 0 ? read.TopP : 1f,
            TopK = read.TopK,
            MinP = read.MinP,
            RepetitionPenalty = read.RepetitionPenalty > 0 ? read.RepetitionPenalty : 1f,
            Seed = (read.Flags & Seed) != 0 ? unchecked((long)read.Seed) : null,
        };
    }

    /// <summary>Runs <paramref name="request"/> to its end on the calling thread, streaming its text to <paramref name="sink"/>.</summary>
    /// <param name="service">The model's chat layer (a lease is held by the caller).</param>
    /// <param name="request">The request.</param>
    /// <param name="sink">Receives the text as it comes; null = none.</param>
    /// <param name="cancellationToken">The host's cancellation, linked with the engine's (a request cut off without it was cut off by an unload).</param>
    public static nint Run(ModelService service, ChatRequest request, TextSink? sink, CancellationToken cancellationToken)
    {
        var run = service.Submit(request, cancellationToken);
        var text = new StringBuilder();
        var reasoning = new StringBuilder();
        ChatEvent? final = null;
        var events = run.ReadAllAsync(CancellationToken.None).GetAsyncEnumerator(CancellationToken.None);
        try
        {
            while (events.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                var e = events.Current;
                if (e.Text is { Length: > 0 } content)
                {
                    text.Append(content);
                    sink?.Send(content);
                }

                if (e.Reasoning is { Length: > 0 } thought)
                {
                    reasoning.Append(thought);
                }

                if (e.Finish is not null)
                {
                    final = e;
                }
            }
        }
        finally
        {
            run.Cancel();
            events.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        int reason = final?.Finish switch
        {
            FinishReason.Stop or FinishReason.ToolCalls => 0,
            FinishReason.Length => 1,
            FinishReason.Timeout => 2,
            FinishReason.Cancelled when cancellationToken.IsCancellationRequested => throw new OperationCanceledException(cancellationToken),
            FinishReason.Cancelled => throw new NativeApiException(NativeStatus.InvalidState, "The request was cut off: the model was unloaded."),
            // A lost device (#668) keeps its own status (SHARPLIGHT_ERROR_DEVICE_LOST) through NativeErrors.
            FinishReason.Error when DeviceLostException.Find(final.Failure) is { } lost => throw lost.Again(),
            FinishReason.Error => throw new NativeApiException(NativeStatus.Internal, "The generation failed: " + (final.Failure?.Message ?? "unknown error")),
            _ => throw new NativeApiException(NativeStatus.Internal, "The request ended without a result."),
        };

        var usage = final!.Usage ?? default;
        var timings = final.Timings ?? default;
        return (nint)Result(reason, usage.PromptTokens, usage.CachedTokens, usage.CompletionTokens, timings, text.ToString(),
            reasoning.Length > 0 ? reasoning.ToString() : null);
    }

    /// <summary>Prefills the prefix of <paramref name="prefix"/> (<see cref="ModelService.WarmUpAsync"/>).</summary>
    public static nint WarmUp(ModelService service, ChatRequest prefix, CancellationToken cancellationToken)
    {
        var result = service.WarmUpAsync(prefix, cancellationToken).GetAwaiter().GetResult();
        return (nint)Result(0, result.PromptTokens, result.CachedTokens, 0, result.Timings with { Decode = TimeSpan.Zero }, "", null);
    }

    private static NativeChatResult* Result(int reason, int prompt, int cached, int generated, GenerationTimings timings, string text, string? reasoning)
        => NativeResult.Write<NativeChatResult>([text, reasoning], strings => new NativeChatResult
        {
            StructSize = (uint)sizeof(NativeChatResult),
            FinishReason = reason,
            PromptTokens = (uint)Math.Max(0, prompt),
            CachedTokens = (uint)Math.Max(0, cached),
            GeneratedTokens = (uint)Math.Max(0, generated),
            QueueMs = timings.QueueWait.TotalMilliseconds,
            PrefillMs = timings.Prefill.TotalMilliseconds,
            DecodeMs = timings.Decode.TotalMilliseconds,
            TotalMs = timings.Total.TotalMilliseconds,
            Text = (byte*)strings[0],
            Reasoning = (byte*)strings[1],
        });
}
