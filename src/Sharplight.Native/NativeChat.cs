using System.Runtime.InteropServices;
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

    /// <summary>The message of hosts built before #1492: <c>role</c> and <c>content</c>.</summary>
    private static readonly uint LegacyMessageSize = (uint)(2 * sizeof(nint));

    /// <summary>More bytes per message than this can only be a garbage <c>message_size</c>.</summary>
    private const uint MaxMessageSize = 4096;

    /// <summary>More parts, tool calls, tools, stop strings or biases than this can only be a garbage count.</summary>
    private const nuint MaxItems = 1 << 20;

    private const uint PartText = 1;
    private const uint PartImage = 2;
    private const uint PartAudio = 3;
    private const uint ToolStrict = 1;

    /// <summary>Checks every value of <paramref name="read"/> and builds the request.</summary>
    /// <param name="read">The host's struct.</param>
    /// <param name="hostSize">The host's <c>struct_size</c>: whether its request has <c>message_size</c>.</param>
    /// <param name="warmUp">For <c>sharplight_model_warm_up</c>: sampling fields are not read.</param>
    public static ChatRequest Build(in NativeChatRequest read, uint hostSize, bool warmUp)
    {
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

        uint stride = MessageStride(read.MessageSize, hostSize);
        var messages = new ChatTurn[(int)read.MessageCount];
        for (int i = 0; i < messages.Length; i++)
        {
            messages[i] = Message((byte*)read.Messages + (nuint)i * stride, stride, i);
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

        var tools = Tools(read);
        return new ChatRequest
        {
            Messages = messages,
            Tools = tools,
            ToolChoice = Choice(read, tools),
            ResponseFormat = (schema is not null ? OutputFormat.JsonSchema(schema) : jsonObject ? OutputFormat.JsonObject : null)?.WithPromptHint((read.Flags & NoSchemaHint) != 0 ? false : null),
            // Reasoning is off unless asked for: the template's enable_thinking, and "none" for models that steer by effort.
            Reasoning = (read.Flags & Thinking) != 0 ? ChatReasoning.On : ChatReasoning.Off,
            Sampling = sampling,
            StopStrings = warmUp ? [] : StopStrings(read),
            MaxTokens = read.MaxTokens > 0 ? read.MaxTokens : DefaultMaxTokens,
            Timeout = read.TimeoutMs > 0 ? TimeSpan.FromMilliseconds(read.TimeoutMs) : null,
        };
    }

    /// <summary>The stride of <c>request.messages</c>: two pointers for hosts before #1492, else <c>message_size</c>, which they must set.</summary>
    private static uint MessageStride(uint messageSize, uint hostSize)
    {
        if (hostSize <= (uint)Marshal.OffsetOf<NativeChatRequest>(nameof(NativeChatRequest.MessageSize)))
        {
            return LegacyMessageSize;
        }

        if (messageSize == 0)
        {
            throw NativeApiException.InvalidArgument(
                "request.message_size is 0: set it to sizeof(sharplight_chat_message) (SHARPLIGHT_CHAT_REQUEST_INIT does).");
        }

        if (messageSize < LegacyMessageSize || messageSize > MaxMessageSize || messageSize % sizeof(nint) != 0)
        {
            throw NativeApiException.InvalidArgument($"request.message_size {messageSize} is not the size of a sharplight_chat_message.");
        }

        return messageSize;
    }

    /// <summary>Reads the message of <paramref name="size"/> bytes at <paramref name="source"/>: fields this library does not know must be 0.</summary>
    private static ChatTurn Message(byte* source, uint size, int i)
    {
        NativeChatMessage read = default;
        var bytes = new ReadOnlySpan<byte>(source, (int)size);
        var known = bytes[..Math.Min(sizeof(NativeChatMessage), bytes.Length)];
        known.CopyTo(new Span<byte>(&read, sizeof(NativeChatMessage)));
        if (bytes[known.Length..].ContainsAnyExcept((byte)0))
        {
            throw NativeApiException.InvalidArgument(
                $"request.messages[{i}] has fields this library (Sharplight {NativeVersion.Text}) does not know; it is older than the host's header.");
        }

        string name = $"request.messages[{i}]";
        string role = Utf8.Read(read.Role, $"{name}.role") ?? throw NativeApiException.InvalidArgument($"{name}.role is NULL.");
        if (role.Length == 0)
        {
            throw NativeApiException.InvalidArgument($"{name}.role is empty.");
        }

        string? content = Utf8.Read(read.Content, $"{name}.content");
        var parts = Parts(read.Parts, read.PartCount, name);
        var calls = ToolCalls(read.ToolCalls, read.ToolCallCount, name);
        if (content is not null && parts is not null)
        {
            throw NativeApiException.InvalidArgument($"{name}.content and {name}.parts are both set; give the text as a text part.");
        }

        if (content is null && parts is null && calls is null)
        {
            throw NativeApiException.InvalidArgument($"{name}.content is NULL (and it has no parts or tool calls).");
        }

        if (calls is not null && role != "assistant")
        {
            throw NativeApiException.InvalidArgument($"{name}.tool_calls are set on a \"{role}\" message; only assistant messages make tool calls.");
        }

        var toolCallId = Utf8.Read(read.ToolCallId, $"{name}.tool_call_id");
        if (role == "tool" && string.IsNullOrEmpty(toolCallId))
        {
            throw NativeApiException.InvalidArgument($"{name} has role \"tool\" but no tool_call_id (the id of the call it answers).");
        }

        var author = Utf8.Read(read.Name, $"{name}.name");
        var reasoning = Utf8.Read(read.Reasoning, $"{name}.reasoning");
        return new ChatTurn(role, content ?? (parts is null ? "" : null), parts, string.IsNullOrEmpty(reasoning) ? null : reasoning, calls,
            string.IsNullOrEmpty(toolCallId) ? null : toolCallId, string.IsNullOrEmpty(author) ? null : author);
    }

    private static ChatPart[]? Parts(NativeChatPart* parts, nuint count, string message)
    {
        if (count == 0)
        {
            return null;
        }

        if (parts == null || count > MaxItems)
        {
            throw NativeApiException.InvalidArgument(parts == null ? $"{message}.parts is NULL." : $"{message}.part_count {count} is not valid.");
        }

        var result = new ChatPart[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Part(parts[i], $"{message}.parts[{i}]");
        }

        return result;
    }

    private static ChatPart Part(in NativeChatPart part, string name)
    {
        if (part.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument($"{name}.reserved is not 0.");
        }

        bool hasData = part.Data != null || part.DataSize > 0;
        bool hasSamples = part.Samples != null || part.Frames > 0 || part.SampleRate > 0 || part.Channels > 0;
        switch (part.Type)
        {
            case PartText:
                if (hasData || hasSamples || part.Format != null)
                {
                    throw NativeApiException.InvalidArgument($"{name} is a text part with data, format or samples.");
                }

                return ChatPart.FromText(Utf8.Read(part.Text, $"{name}.text") ?? throw NativeApiException.InvalidArgument($"{name}.text is NULL."));
            case PartImage:
                if (part.Text != null || hasSamples)
                {
                    throw NativeApiException.InvalidArgument($"{name} is an image part with text or samples.");
                }

                return ChatPart.FromImage(new ImageData(Data(part, name), Utf8.Read(part.Format, $"{name}.format"), null));
            case PartAudio:
                if (part.Text != null)
                {
                    throw NativeApiException.InvalidArgument($"{name} is an audio part with text.");
                }

                if (hasData == hasSamples)
                {
                    throw NativeApiException.InvalidArgument($"{name}: give the recording either as data (an encoded file) or as samples.");
                }

                if (hasSamples)
                {
                    if (part.Format != null)
                    {
                        throw NativeApiException.InvalidArgument($"{name}.format is set for decoded samples.");
                    }

                    float[] samples;
                    try
                    {
                        samples = Exports.ReadAudio(part.Samples, part.Frames, part.SampleRate, part.Channels);
                    }
                    catch (NativeApiException e)
                    {
                        throw NativeApiException.InvalidArgument($"{name}: {e.Message}");
                    }

                    if (samples.Length == 0)
                    {
                        throw NativeApiException.InvalidArgument($"{name}.frames is 0: the recording is empty.");
                    }

                    return ChatPart.FromAudio(AudioData.FromSamples(new Audio.AudioBuffer(samples, (int)part.SampleRate, (int)part.Channels)));
                }

                return ChatPart.FromAudio(new AudioData(Data(part, name), Utf8.Read(part.Format, $"{name}.format")));
            default:
                throw NativeApiException.InvalidArgument($"{name}.type {part.Type} is not a SHARPLIGHT_PART_* kind this library knows.");
        }
    }

    /// <summary>A copy of the part's encoded file (the host's buffer is only valid during the call).</summary>
    private static byte[] Data(in NativeChatPart part, string name)
    {
        if (part.Data == null || part.DataSize == 0)
        {
            throw NativeApiException.InvalidArgument($"{name}.data is {(part.Data == null ? "NULL" : "empty")}.");
        }

        if (part.DataSize > (nuint)Array.MaxLength)
        {
            throw NativeApiException.InvalidArgument($"{name}.data_size {part.DataSize} is too large.");
        }

        return new ReadOnlySpan<byte>(part.Data, (int)part.DataSize).ToArray();
    }

    private static ToolCall[]? ToolCalls(NativeToolCall* calls, nuint count, string message)
    {
        if (count == 0)
        {
            return null;
        }

        if (calls == null || count > MaxItems)
        {
            throw NativeApiException.InvalidArgument(calls == null ? $"{message}.tool_calls is NULL." : $"{message}.tool_call_count {count} is not valid.");
        }

        var result = new ToolCall[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            string name = $"{message}.tool_calls[{i}]";
            string function = Utf8.Read(calls[i].Name, $"{name}.name") ?? "";
            if (function.Length == 0)
            {
                throw NativeApiException.InvalidArgument($"{name}.name is NULL or empty.");
            }

            string arguments = Utf8.Read(calls[i].Arguments, $"{name}.arguments") ?? "{}";
            result[i] = new ToolCall(Utf8.Read(calls[i].Id, $"{name}.id") ?? $"call_{i}", function, string.IsNullOrWhiteSpace(arguments) ? "{}" : arguments);
        }

        return result;
    }

    private static ToolSpec[] Tools(in NativeChatRequest read)
    {
        if (read.ToolCount == 0)
        {
            return [];
        }

        if (read.Tools == null || read.ToolCount > MaxItems)
        {
            throw NativeApiException.InvalidArgument(read.Tools == null ? "request.tools is NULL." : $"request.tool_count {read.ToolCount} is not valid.");
        }

        var result = new ToolSpec[(int)read.ToolCount];
        var names = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < result.Length; i++)
        {
            ref readonly var tool = ref read.Tools[i];
            string name = $"request.tools[{i}]";
            if (tool.Reserved != 0 || (tool.Flags & ~ToolStrict) != 0)
            {
                throw NativeApiException.InvalidArgument($"{name}: reserved is not 0 or flags 0x{tool.Flags:x} has unknown flags.");
            }

            string function = Utf8.Read(tool.Name, $"{name}.name") ?? "";
            if (function.Length == 0)
            {
                throw NativeApiException.InvalidArgument($"{name}.name is NULL or empty.");
            }

            if (!names.Add(function))
            {
                throw NativeApiException.InvalidArgument($"{name}.name \"{function}\" is offered twice.");
            }

            var parameters = Utf8.Read(tool.Parameters, $"{name}.parameters");
            if (parameters is not null)
            {
                try
                {
                    using var parsed = System.Text.Json.JsonDocument.Parse(parameters);
                    if (parsed.RootElement.ValueKind != System.Text.Json.JsonValueKind.Object)
                    {
                        throw NativeApiException.InvalidArgument($"{name}.parameters is no JSON object (a JSON schema of the arguments).");
                    }
                }
                catch (System.Text.Json.JsonException e)
                {
                    throw NativeApiException.InvalidArgument($"{name}.parameters is not valid JSON: {e.Message}");
                }
            }

            result[i] = new ToolSpec(function, Utf8.Read(tool.Description, $"{name}.description"), parameters, (tool.Flags & ToolStrict) != 0);
        }

        return result;
    }

    private static ToolChoice Choice(in NativeChatRequest read, ToolSpec[] tools)
    {
        var function = Utf8.Read(read.ToolChoiceFunction, "request.tool_choice_function");
        if (function is not null && read.ToolChoice != 3)
        {
            throw NativeApiException.InvalidArgument("request.tool_choice_function is set without SHARPLIGHT_TOOL_CHOICE_FUNCTION.");
        }

        if (read.ToolChoice is 2 or 3 && tools.Length == 0)
        {
            throw NativeApiException.InvalidArgument("request.tool_choice asks for a tool call, but request.tools is empty.");
        }

        switch (read.ToolChoice)
        {
            case 0:
                return ToolChoice.Auto;
            case 1:
                return ToolChoice.None;
            case 2:
                return ToolChoice.Required;
            case 3:
                if (string.IsNullOrEmpty(function) || !tools.Any(t => t.Name == function))
                {
                    throw NativeApiException.InvalidArgument($"request.tool_choice_function \"{function}\" is not one of request.tools.");
                }

                return ToolChoice.Function(function);
            default:
                throw NativeApiException.InvalidArgument($"request.tool_choice {read.ToolChoice} is not a SHARPLIGHT_TOOL_CHOICE_* value.");
        }
    }

    private static string[] StopStrings(in NativeChatRequest read)
    {
        if (read.StopCount == 0)
        {
            return [];
        }

        if (read.Stop == null || read.StopCount > MaxItems)
        {
            throw NativeApiException.InvalidArgument(read.Stop == null ? "request.stop is NULL." : $"request.stop_count {read.StopCount} is not valid.");
        }

        var result = new string[(int)read.StopCount];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Utf8.Read(read.Stop[i], $"request.stop[{i}]") ?? "";
            if (result[i].Length == 0)
            {
                throw NativeApiException.InvalidArgument($"request.stop[{i}] is NULL or empty.");
            }
        }

        return result;
    }

    private static Dictionary<int, float>? LogitBias(in NativeChatRequest read)
    {
        if (read.LogitBiasCount == 0)
        {
            return null;
        }

        if (read.LogitBias == null || read.LogitBiasCount > MaxItems)
        {
            throw NativeApiException.InvalidArgument(read.LogitBias == null ? "request.logit_bias is NULL." : $"request.logit_bias_count {read.LogitBiasCount} is not valid.");
        }

        var result = new Dictionary<int, float>();
        for (int i = 0; i < (int)read.LogitBiasCount; i++)
        {
            var entry = read.LogitBias[i];
            if (entry.Token < 0 || !float.IsFinite(entry.Bias))
            {
                throw NativeApiException.InvalidArgument($"request.logit_bias[{i}] (token {entry.Token}, bias {entry.Bias}) is not valid.");
            }

            result[entry.Token] = result.GetValueOrDefault(entry.Token) + entry.Bias;
        }

        return result;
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

        if (!float.IsFinite(read.PresencePenalty) || !float.IsFinite(read.FrequencyPenalty))
        {
            throw NativeApiException.InvalidArgument($"request.presence_penalty {read.PresencePenalty} / frequency_penalty {read.FrequencyPenalty} is not valid.");
        }

        return new SamplingOptions
        {
            Temperature = read.Temperature,
            TopP = read.TopP > 0 ? read.TopP : 1f,
            TopK = read.TopK,
            MinP = read.MinP,
            RepetitionPenalty = read.RepetitionPenalty > 0 ? read.RepetitionPenalty : 1f,
            PresencePenalty = read.PresencePenalty,
            FrequencyPenalty = read.FrequencyPenalty,
            LogitBias = LogitBias(read),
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
        var calls = new List<ToolCall>();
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

                if (e.ToolCall is { } call)
                {
                    calls.Add(call);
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
            FinishReason.Stop => calls.Count > 0 ? 3 : 0,
            FinishReason.ToolCalls => 3,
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
            reasoning.Length > 0 ? reasoning.ToString() : null, calls);
    }

    /// <summary>Prefills the prefix of <paramref name="prefix"/> (<see cref="ModelService.WarmUpAsync"/>).</summary>
    public static nint WarmUp(ModelService service, ChatRequest prefix, CancellationToken cancellationToken)
    {
        var result = service.WarmUpAsync(prefix, cancellationToken).GetAwaiter().GetResult();
        return (nint)Result(0, result.PromptTokens, result.CachedTokens, 0, result.Timings with { Decode = TimeSpan.Zero }, "", null, []);
    }

    private static NativeChatResult* Result(int reason, int prompt, int cached, int generated, GenerationTimings timings, string text, string? reasoning,
        List<ToolCall> calls)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeChatResult>(1);
        int callsAt = block.Reserve<NativeToolCall>(calls.Count);
        int textAt = block.Reserve(text);
        int reasoningAt = block.Reserve(reasoning);
        var strings = calls.Select(c => (Id: block.Reserve(c.Id), Name: block.Reserve(c.Name), Arguments: block.Reserve(c.ArgumentsJson))).ToArray();
        block.Allocate();
        var written = block.At<NativeToolCall>(callsAt);
        for (int i = 0; i < strings.Length; i++)
        {
            written[i] = new NativeToolCall
            {
                Id = block.Put(strings[i].Id, calls[i].Id),
                Name = block.Put(strings[i].Name, calls[i].Name),
                Arguments = block.Put(strings[i].Arguments, calls[i].ArgumentsJson),
            };
        }

        var result = block.At<NativeChatResult>(header);
        *result = new NativeChatResult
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
            Text = block.Put(textAt, text),
            Reasoning = block.Put(reasoningAt, reasoning),
            ToolCallSize = (uint)sizeof(NativeToolCall),
            ToolCalls = written,
            ToolCallCount = (nuint)calls.Count,
        };
        return result;
    }
}
