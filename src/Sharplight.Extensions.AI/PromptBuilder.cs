using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;
using Sharplight.Templating;
using Sharplight.Vision;
using AIChatMessage = Microsoft.Extensions.AI.ChatMessage;
using TChatMessage = Sharplight.Templating.ChatMessage;

namespace Sharplight.Extensions.AI;

/// <summary>Maps <see cref="AIChatMessage"/>s and <see cref="ChatOptions"/> onto the chat template and <see cref="TextGenerationOptions"/>.</summary>
internal static class PromptBuilder
{
    public static PreparedRequest Prepare(ChatTemplate template, IEnumerable<AIChatMessage> messages, ChatOptions? options,
        SharplightChatClientOptions clientOptions, bool supportsImages, ReasoningMarkers reasoning)
    {
        var images = new List<RgbImage>();
        var msgs = MapMessages(messages, options, clientOptions, supportsImages, images);

        IReadOnlyList<ToolDefinition>? tools = null;
        bool useTools = options?.Tools is { Count: > 0 } && options.ToolMode is not NoneChatToolMode;
        if (useTools)
        {
            tools = MapTools(options!.Tools!);
        }

        // Thinking is one option (#1082, #1088): the call's ChatOptions.Reasoning, else the client's default; without either it is off.
        var thinking = ServingChatClient.Reasoning(options) ?? clientOptions.DefaultReasoning;
        var extra = new Dictionary<string, object?>(clientOptions.TemplateVariables)
        {
            ["enable_thinking"] = false,
        };
        if (options?.AdditionalProperties is { } ap)
        {
            foreach (var kv in ap)
            {
                if (kv.Key.StartsWith("template.", StringComparison.Ordinal))
                {
                    extra[kv.Key["template.".Length..]] = kv.Value;
                }
            }
        }

        // As in ModelService, a reasoning option wins over an enable_thinking among the template variables.
        if (thinking is not null)
        {
            extra["enable_thinking"] = thinking.Enabled;
        }

        bool continues = ServingChatClient.ContinuesFinalMessage(options);
        string prompt = continues ? RenderContinuation(template, msgs, extra, tools) : template.Render(msgs, addGenerationPrompt: true, extra, tools);
        return new PreparedRequest
        {
            Prompt = prompt,
            Images = images,
            Options = MapOptions(options, clientOptions),
            Tools = new ToolSchemas(useTools ? options!.Tools : null),
            HasTools = tools is { Count: > 0 },
            StartsInReasoning = ChatOutputParser.PromptEndsInReasoning(prompt, reasoning.Start),
            ContinuesText = continues,
        };
    }

    // As ModelService (#2281): the last message, an unfinished assistant answer, is continued; a request that cannot be continued is an argument error.
    private static string RenderContinuation(ChatTemplate template, List<TChatMessage> msgs, Dictionary<string, object?> extra, IReadOnlyList<ToolDefinition>? tools)
    {
        try
        {
            return template.RenderContinuation(msgs, extra, tools);
        }
        catch (InvalidOperationException e)
        {
            throw new ArgumentException(e.Message, "messages", e);
        }
    }

    public static TextGenerationOptions MapOptions(ChatOptions? o, SharplightChatClientOptions client)
    {
        var s = client.DefaultSampling;
        if (o is not null)
        {
            if (o.Temperature is { } t)
            {
                s = s with { Temperature = t };
            }

            if (o.TopP is { } p)
            {
                s = s with { TopP = p };
            }

            if (o.TopK is { } k)
            {
                s = s with { TopK = k };
            }

            if (o.Seed is { } seed)
            {
                s = s with { Seed = seed };
            }
        }
        return new TextGenerationOptions
        {
            MaxTokens = Math.Max(1, o?.MaxOutputTokens ?? client.DefaultMaxOutputTokens),
            Sampling = s,
            StopStrings = o?.StopSequences is { Count: > 0 } ss ? [.. ss] : [],
            // The backend keeps the control tokens the chat template and the stop strings name (#677).
            SkipSpecialTokens = true,
        };
    }

    public static List<TChatMessage> MapMessages(IEnumerable<AIChatMessage> messages, ChatOptions? options,
        SharplightChatClientOptions clientOptions, bool supportsImages, List<RgbImage> images)
    {
        var result = new List<TChatMessage>();
        string? system = options?.Instructions;
        bool hint = options?.AdditionalProperties?.TryGetValue(ServingChatClient.ResponseFormatHintProperty, out var flag) == true && flag is bool on
            ? on
            : clientOptions.ResponseFormatHint ?? true;
        if (hint && options?.ResponseFormat is ChatResponseFormatJson json)
        {
            // The serving layer's wording (ModelService), so both clients render the same prompt for the same request.
            var format = json.Schema is { } schema ? OutputFormat.JsonSchema(schema.GetRawText()) : OutputFormat.JsonObject;
            string fmt = format.PromptHint!;
            system = system is null ? fmt : system + "\n\n" + fmt;
        }

        foreach (var m in messages)
        {
            string role = m.Role == ChatRole.System || m.Role.Value == "developer" ? "system"
                : m.Role == ChatRole.Assistant ? "assistant"
                : m.Role == ChatRole.Tool ? "tool" : "user";

            var parts = new List<ChatContentPart>();
            var text = new System.Text.StringBuilder();
            var reasoning = new System.Text.StringBuilder();
            var calls = new List<ChatToolCall>();
            var toolResults = new List<TChatMessage>();
            bool hasImage = false;

            foreach (var c in m.Contents)
            {
                switch (c)
                {
                    case TextContent tc:
                        text.Append(tc.Text);
                        parts.Add(ChatContentPart.FromText(tc.Text));
                        break;
                    case TextReasoningContent rc:
                        reasoning.Append(rc.Text);
                        break;
                    case DataContent dc when dc.HasTopLevelMediaType("image"):
                        if (!supportsImages)
                        {
                            throw new NotSupportedException("The model has no vision tower; images are not supported.");
                        }

                        images.Add(ImageDecoding.Decode(dc, clientOptions.ImageDecoder));
                        parts.Add(ChatContentPart.Image());
                        hasImage = true;
                        break;
                    case DataContent dc when dc.HasTopLevelMediaType("audio"):
                        throw new NotSupportedException($"Audio content ('{dc.MediaType}') needs the serving engine: use a {nameof(ServingChatClient)} over a "
                            + "ModelService with audio input (MiniCPM-o); this client takes text and images only.");
                    case DataContent dc:
                        throw new NotSupportedException($"Unsupported content type '{dc.MediaType}'. Only text and images are supported.");
                    case UriContent uc:
                        throw new NotSupportedException($"UriContent ('{uc.Uri}') is not supported; download the image and pass it as DataContent.");
                    case FunctionCallContent fc:
                        calls.Add(new ChatToolCall(fc.CallId, fc.Name, ToPlain(fc.Arguments)));
                        break;
                    case FunctionResultContent fr:
                        toolResults.Add(new TChatMessage("tool", Content: ResultToString(fr.Result), ToolCallId: fr.CallId));
                        break;
                }
            }

            if (role == "system")
            {
                // System text is hoisted into one leading system message (templates require it first).
                if (text.Length > 0)
                {
                    system = system is null ? text.ToString() : system + "\n\n" + text;
                }

                continue;
            }
            if (role == "tool")
            {
                if (toolResults.Count == 0 && text.Length > 0)
                {
                    result.Add(new TChatMessage("tool", text.ToString()));
                }
            }
            else if (text.Length == 0 && calls.Count == 0 && !hasImage && toolResults.Count > 0)
            {
                // A message carrying only function results: the results below are the whole content.
            }
            else if (hasImage)
            {
                if (role != "user")
                {
                    throw new NotSupportedException("Images are only supported in user messages.");
                }

                result.Add(new TChatMessage(role, Parts: parts));
            }
            else
            {
                result.Add(new TChatMessage(role,
                    Content: text.Length == 0 && calls.Count > 0 ? null : text.ToString(),
                    ReasoningContent: reasoning.Length > 0 ? reasoning.ToString() : null,
                    ToolCalls: calls.Count > 0 ? calls : null));
            }

            result.AddRange(toolResults);
        }

        if (!string.IsNullOrEmpty(system))
        {
            result.Insert(0, new TChatMessage("system", system));
        }

        return result;
    }

    public static List<ToolDefinition> MapTools(IEnumerable<AITool> tools)
    {
        var list = new List<ToolDefinition>();
        foreach (var t in tools)
        {
            if (t is not AIFunctionDeclaration f)
            {
                continue; // hosted tools (web search, ...) can't run locally
            }

            using var ms = new MemoryStream();
            using (var w = new Utf8JsonWriter(ms))
            {
                w.WriteStartObject();
                w.WriteString("name", f.Name);
                if (!string.IsNullOrEmpty(f.Description))
                {
                    w.WriteString("description", f.Description);
                }

                if (f.JsonSchema.ValueKind == JsonValueKind.Object)
                {
                    w.WritePropertyName("parameters");
                    f.JsonSchema.WriteTo(w);
                }
                w.WriteEndObject();
            }
            list.Add(ToolDefinition.FromJson(System.Text.Encoding.UTF8.GetString(ms.ToArray())));
        }
        return list;
    }

    private static string ResultToString(object? result) => result switch
    {
        null => "",
        string s => s,
        JsonElement { ValueKind: JsonValueKind.String } e => e.GetString()!,
        JsonElement e => e.GetRawText(),
        _ => JsonSerializer.Serialize(result, AIJsonUtilities.DefaultOptions.GetTypeInfo(result.GetType())),
    };

    /// <summary>Converts call arguments (often <see cref="JsonElement"/>s) to plain values the template engine understands.</summary>
    private static Dictionary<string, object?>? ToPlain(IDictionary<string, object?>? args)
    {
        if (args is null)
        {
            return null;
        }

        var d = new Dictionary<string, object?>();
        foreach (var kv in args)
        {
            d[kv.Key] = ToPlain(kv.Value);
        }

        return d;
    }

    private static object? ToPlain(object? v) => v switch
    {
        JsonElement e => e.ValueKind switch
        {
            JsonValueKind.String => e.GetString(),
            JsonValueKind.Number => e.TryGetInt64(out var l) ? (object)l : e.GetDouble(),
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            JsonValueKind.Object => e.EnumerateObject().ToDictionary(p => p.Name, p => ToPlain(p.Value)),
            JsonValueKind.Array => e.EnumerateArray().Select(x => ToPlain(x)).ToList(),
            _ => null,
        },
        _ => v,
    };
}
