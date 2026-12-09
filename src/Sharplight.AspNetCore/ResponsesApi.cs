using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;

namespace Sharplight.AspNetCore;

/// <summary>
/// OpenAI Responses API (<c>POST /v1/responses</c>, #1007) over the chat engine of <c>/v1/chat/completions</c>: <c>input</c> as a string
/// or an item list (messages, <c>reasoning</c>, <c>function_call</c>, <c>function_call_output</c>), <c>instructions</c>, function
/// <c>tools</c>, <c>tool_choice</c>, <c>text.format</c>, <c>max_output_tokens</c>, <c>reasoning.effort</c> / <c>reasoning.max_tokens</c>, non-streaming and SSE
/// streaming. Stateless: nothing is stored, so <c>previous_response_id</c> and <c>conversation</c> are refused and <c>store</c> is
/// answered as false (clients such as Codex CLI send the full history with <c>store: false</c>).
/// </summary>
internal static class ResponsesApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>Maps <c>POST /v1/responses</c>.</summary>
        public IEndpointRouteBuilder MapOpenAiResponses()
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            routes.MapPost("/v1/responses", http => Responses(http, ctx));
            return routes;
        }
    }

    // ---- items ------------------------------------------------------------------------------------------------------

    internal static JsonObject OutputText(string text)
        => new() { ["type"] = "output_text", ["text"] = text, ["annotations"] = new JsonArray(), ["logprobs"] = new JsonArray() };

    internal static JsonObject ReasoningText(string text) => new() { ["type"] = "reasoning_text", ["text"] = text };

    /// <summary>An assistant <c>message</c> item; <paramref name="text"/> null = no content part yet (streaming).</summary>
    internal static JsonObject MessageItem(string? text, string status) => new()
    {
        ["id"] = "msg_" + NewId(), ["type"] = "message", ["status"] = status, ["role"] = "assistant",
        ["content"] = text is null ? new JsonArray() : new JsonArray(OutputText(text)),
    };

    /// <summary>A <c>reasoning</c> item with the raw reasoning as <c>reasoning_text</c> content (no summary, no encrypted content).</summary>
    internal static JsonObject ReasoningItem(string? text) => new()
    {
        ["id"] = "rs_" + NewId(), ["type"] = "reasoning", ["summary"] = new JsonArray(),
        ["content"] = text is null ? new JsonArray() : new JsonArray(ReasoningText(text)),
    };

    internal static JsonObject FunctionCallItem(ToolCall call) => new()
    {
        ["id"] = "fc_" + (call.Id.StartsWith("call_", StringComparison.Ordinal) ? call.Id[5..] : NewId()), ["type"] = "function_call", ["status"] = "completed",
        ["arguments"] = call.ArgumentsJson, ["call_id"] = call.Id, ["name"] = call.Name,
    };

    private static string NewId() => Guid.NewGuid().ToString("N")[..24];

    // ---- request parsing --------------------------------------------------------------------------------------------

    /// <summary>The text of a content given as a string or as a list of text parts (<c>input_text</c>, <c>output_text</c>, ...).</summary>
    private static string TextOf(JsonElement content, string param)
    {
        if (content.ValueKind == JsonValueKind.String)
        {
            return content.GetString()!;
        }

        if (content.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"{param} must be a string or an array.", param);
        }

        var texts = new List<string>();
        foreach (var part in content.EnumerateArray())
        {
            texts.Add(part.Str("type") switch
            {
                "input_text" or "output_text" or "text" or "summary_text" or "reasoning_text" => part.Str("text") ?? "",
                "refusal" => part.Str("refusal") ?? "",
                var t => throw ApiException.BadRequest($"Unsupported content part type '{t}' in {param}.", param),
            });
        }

        return string.Join("\n", texts);
    }

    /// <summary>A <c>message</c> item of another role than assistant.</summary>
    private static ChatTurn ParseMessage(string role, JsonElement content, string param)
    {
        if (content.ValueKind == JsonValueKind.String)
        {
            return new ChatTurn(role, content.GetString());
        }

        if (content.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest($"{param} must be a string or an array.", param);
        }

        var parts = new List<ChatPart>();
        foreach (var part in content.EnumerateArray())
        {
            switch (part.Str("type"))
            {
                case "input_text" or "output_text" or "text":
                    parts.Add(ChatPart.FromText(part.Str("text") ?? ""));
                    break;
                case "input_image":
                    string url = part.Str("image_url") ?? throw ApiException.BadRequest("input_image needs 'image_url' (file ids are not supported).", param);
                    parts.Add(ChatPart.FromImage(OpenAiApi.ParseImageUrl(url)! with { Detail = OpenAiApi.ParseImageDetail(part.Str("detail"), param) }));
                    break;
                case "input_audio":
                    parts.Add(ChatPart.FromAudio(OpenAiApi.ParseInputAudio(part.Get("input_audio"), 0)));
                    break;
                case var t:
                    throw ApiException.BadRequest($"Unsupported content part type '{t}' in {param}.", param);
            }
        }

        // Text-only content stays a plain string: chat templates expect one for system messages.
        return parts.All(p => p.Type == "text") ? new ChatTurn(role, string.Join("\n", parts.Select(p => p.Text))) : new ChatTurn(role, null, parts);
    }

    /// <summary>The conversation of <c>instructions</c> and <c>input</c>; assistant text, reasoning and function calls in a row become one assistant turn.</summary>
    internal static List<ChatTurn> ParseInput(JsonElement b)
    {
        var turns = new List<ChatTurn>();
        if (b.Str("instructions") is { Length: > 0 } instructions)
        {
            turns.Add(new ChatTurn("system", instructions));
        }

        var input = b.Get("input") ?? throw ApiException.BadRequest("'input' is required.", "input");
        if (input.ValueKind == JsonValueKind.String)
        {
            turns.Add(new ChatTurn("user", input.GetString()));
            return turns;
        }

        if (input.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'input' must be a string or an array of items.", "input");
        }

        var text = new List<string>();
        var reasoning = new StringBuilder();
        var calls = new List<ToolCall>();
        void Flush()
        {
            if (text.Count > 0 || reasoning.Length > 0 || calls.Count > 0)
            {
                // Content is "" rather than null for a turn of only calls: templates such as Qwen3's test `'</think>' in message.content`.
                turns.Add(new ChatTurn("assistant", string.Join("\n", text), null, reasoning.Length > 0 ? reasoning.ToString() : null, calls.Count > 0 ? [.. calls] : null));
            }

            text.Clear();
            reasoning.Clear();
            calls.Clear();
        }

        int i = 0;
        foreach (var item in input.EnumerateArray())
        {
            string param = $"input[{i++}]";
            if (item.ValueKind != JsonValueKind.Object)
            {
                throw ApiException.BadRequest($"{param} must be an object.", param);
            }

            string? type = item.Str("type") ?? (item.Get("role") is not null ? "message" : null);
            switch (type)
            {
                case "message":
                {
                    string role = item.Str("role") ?? throw ApiException.BadRequest($"{param}.role is required.", param);
                    var content = item.Get("content") ?? throw ApiException.BadRequest($"{param}.content is required.", param);
                    if (role == "assistant")
                    {
                        if (calls.Count > 0)
                        {
                            Flush();
                        }

                        text.Add(TextOf(content, param + ".content"));
                        break;
                    }

                    if (role is not ("user" or "system" or "developer"))
                    {
                        throw ApiException.BadRequest($"Invalid role '{role}' in {param}.", param + ".role");
                    }

                    Flush();
                    role = role == "developer" ? "system" : role;
                    var turn = ParseMessage(role, content, param + ".content");
                    // Instructions and the system / developer messages before the conversation are one system message: chat templates take one.
                    if (role == "system" && turns.Count > 0 && turns.All(t => t.Role == "system") && turn.Content is not null)
                    {
                        turns[^1] = turns[^1] with { Content = turns[^1].Content + "\n\n" + turn.Content };
                    }
                    else
                    {
                        turns.Add(turn);
                    }

                    break;
                }

                case "reasoning":
                    if (text.Count > 0 || calls.Count > 0)
                    {
                        Flush();
                    }

                    var parts = item.Get("content") is { ValueKind: JsonValueKind.Array } c && c.GetArrayLength() > 0 ? c : item.Get("summary");
                    if (parts is { } p)
                    {
                        reasoning.Append(TextOf(p, param + ".content"));
                    }

                    break;
                case "function_call":
                {
                    var args = item.Get("arguments");
                    string argText = args is { ValueKind: JsonValueKind.String } ? args.Value.GetString()! : args?.GetRawText() ?? "{}";
                    calls.Add(new ToolCall(item.Str("call_id") ?? throw ApiException.BadRequest($"{param}.call_id is required.", param),
                        item.Str("name") ?? throw ApiException.BadRequest($"{param}.name is required.", param), argText));
                    break;
                }

                case "function_call_output":
                {
                    Flush();
                    var output = item.Get("output") ?? throw ApiException.BadRequest($"{param}.output is required.", param);
                    turns.Add(new ChatTurn("tool", TextOf(output, param + ".output"), ToolCallId: item.Str("call_id")));
                    break;
                }

                case "item_reference":
                    throw ApiException.BadRequest($"{param}: item references need stored responses, which this server does not keep; send the items themselves.", param);
                case var t:
                    throw ApiException.BadRequest($"Unsupported input item type '{t}' in {param}.", param);
            }
        }

        Flush();
        if (!turns.Any(t => t.Role != "system"))
        {
            throw ApiException.BadRequest("'input' must contain at least one message.", "input");
        }

        return turns;
    }

    /// <summary>The function tools; hosted tools (web search, file search, ...) are not offered by this server and are left out.</summary>
    private static List<ToolSpec> ParseTools(JsonElement b)
        => [.. b.Arr("tools").Where(t => t.Str("type") == "function").Select(OpenAiApi.ParseTool)];

    private static ToolChoice ParseToolChoice(JsonElement b)
    {
        if (b.Get("tool_choice") is not { } tc)
        {
            return ToolChoice.Auto;
        }

        if (tc.ValueKind == JsonValueKind.String)
        {
            return tc.GetString() switch
            {
                "none" => ToolChoice.None, "required" => ToolChoice.Required, "auto" => ToolChoice.Auto,
                var s => throw ApiException.BadRequest($"Invalid tool_choice '{s}'.", "tool_choice"),
            };
        }

        return tc.Str("type") switch
        {
            "function" => ToolChoice.Function(tc.Str("name") ?? throw ApiException.BadRequest("tool_choice.name is required.", "tool_choice")),
            var t => throw ApiException.BadRequest($"Unsupported tool_choice type '{t}'.", "tool_choice"),
        };
    }

    /// <summary>Structured outputs: <c>text.format</c> (<c>text</c>, <c>json_object</c>, <c>json_schema</c> with the schema on the format itself).</summary>
    private static OutputFormat? ParseFormat(JsonElement b)
    {
        if (b.Obj("text")?.Obj("format") is not { } format)
        {
            return null;
        }

        return format.Str("type") switch
        {
            null or "text" => null,
            "json_object" => OutputFormat.JsonObject,
            "json_schema" => format.Get("schema") is { } schema
                ? OutputFormat.JsonSchema(schema.ValueKind == JsonValueKind.String ? schema.GetString()! : schema.GetRawText())
                : OutputFormat.JsonObject,
            var t => throw ApiException.BadRequest($"Invalid text.format type '{t}'.", "text.format"),
        };
    }

    private static ChatRequest ParseRequest(JsonElement b, SharplightServerContext ctx, HttpContext http)
    {
        if (b.Str("previous_response_id") is not null)
        {
            throw ApiException.BadRequest("'previous_response_id' is not supported: this server stores no responses; send the whole conversation in 'input'.", "previous_response_id");
        }

        if (b.Get("conversation") is { ValueKind: not JsonValueKind.Null })
        {
            throw ApiException.BadRequest("'conversation' is not supported: this server stores no conversations; send the whole conversation in 'input'.", "conversation");
        }

        if (b.Bool("background") == true)
        {
            throw ApiException.BadRequest("'background' responses are not supported.", "background");
        }

        var tools = ParseTools(b);
        SharplightServerContext.CheckTools(http, tools.Select(tool => tool.Name));
        string? effort = b.Obj("reasoning")?.Str("effort");
        // reasoning.max_tokens (OpenRouter's extension, #2642): a reasoning budget; max_output_tokens then counts the answer. Without an effort it
        // keeps the template's default thinking (ChatReasoning.Default, #2652).
        int? budget = b.Obj("reasoning")?.Int("max_tokens");
        if (budget < 0)
        {
            throw ApiException.BadRequest("reasoning.max_tokens must be 0 or more.", "reasoning.max_tokens");
        }

        var reasoning = effort is { Length: > 0 } ? ChatReasoning.WithEffort(effort) : budget is not null ? ChatReasoning.Default : null;
        return new ChatRequest
        {
            Messages = SharplightServerContext.WithSystemPrompt(http, ParseInput(b)), Tools = tools, ToolChoice = ParseToolChoice(b),
            Sampling = OpenAiApi.ParseSampling(b, ctx.DefaultSampling(http)),
            MaxTokens = SharplightServerContext.MaxTokens(http, b.Int("max_output_tokens"), 0),
            Timeout = ctx.RequestTimeout(http), Reasoning = budget is not null ? reasoning?.WithMaxTokens(budget) : reasoning,
            ResponseFormat = ParseFormat(b)?.WithPromptHint(ctx.ResponseFormatHint(http, b.Bool("response_format_hint"))),
            Tenant = SharplightServerContext.TenantOf(http, b.Str("safety_identifier") ?? b.Str("user")),
            CachePartition = SharplightServerContext.CachePartition(http), CacheSalt = ctx.CacheSalt(http, b.Str("cache_salt")),
        };
    }

    // ---- responses --------------------------------------------------------------------------------------------------

    /// <summary>The response object around <paramref name="output"/>, echoing the request's settings as OpenAI does.</summary>
    private static JsonObject ResponseObject(JsonElement b, string id, long createdAt, string model, string status, JsonArray output, GenerationUsage? usage,
        string? incompleteReason = null, JsonObject? error = null)
    {
        static JsonNode? Echo(JsonElement? e) => e is { } v ? JsonNode.Parse(v.GetRawText()) : null;
        var tools = new JsonArray(b.Arr("tools").Where(t => t.Str("type") == "function").Select(t => Echo(t)).ToArray());
        return new JsonObject
        {
            ["id"] = id, ["object"] = "response", ["created_at"] = createdAt, ["status"] = status, ["background"] = false,
            ["error"] = error, ["incomplete_details"] = incompleteReason is null ? null : new JsonObject { ["reason"] = incompleteReason },
            ["instructions"] = Echo(b.Get("instructions")), ["max_output_tokens"] = Echo(b.Get("max_output_tokens")), ["model"] = model,
            ["output"] = output, ["parallel_tool_calls"] = b.Bool("parallel_tool_calls") ?? true, ["previous_response_id"] = null,
            ["reasoning"] = new JsonObject { ["effort"] = b.Obj("reasoning")?.Str("effort"), ["summary"] = null },
            ["store"] = false, ["temperature"] = Echo(b.Get("temperature")) ?? 1.0,
            ["text"] = new JsonObject { ["format"] = Echo(b.Obj("text")?.Get("format")) ?? new JsonObject { ["type"] = "text" } },
            ["tool_choice"] = Echo(b.Get("tool_choice")) ?? "auto", ["tools"] = tools, ["top_p"] = Echo(b.Get("top_p")) ?? 1.0,
            ["truncation"] = "disabled", ["usage"] = usage is { } u ? UsageJson(u) : null, ["user"] = Echo(b.Get("user")),
            ["metadata"] = Echo(b.Get("metadata")) ?? new JsonObject(),
        };
    }

    private static JsonObject UsageJson(GenerationUsage u) => new()
    {
        ["input_tokens"] = u.PromptTokens, ["input_tokens_details"] = new JsonObject { ["cached_tokens"] = u.CachedTokens },
        ["output_tokens"] = u.CompletionTokens, ["output_tokens_details"] = new JsonObject { ["reasoning_tokens"] = u.ReasoningTokens }, ["total_tokens"] = u.TotalTokens,
    };

    private static JsonArray OutputItems(ChatChoice choice)
    {
        var output = new JsonArray();
        if (choice.Reasoning is not null)
        {
            output.Add((JsonNode)ReasoningItem(choice.Reasoning));
        }

        if (choice.Text.Length > 0 || choice.ToolCalls.Count == 0)
        {
            output.Add((JsonNode)MessageItem(choice.Text, "completed"));
        }

        foreach (var call in choice.ToolCalls)
        {
            output.Add((JsonNode)FunctionCallItem(call));
        }

        return output;
    }

    private static async Task Responses(HttpContext http, SharplightServerContext ctx)
    {
        using var doc = await HttpJson.ReadBodyAsync(http, ctx.Options.MaxRequestBodyBytes);
        var b = doc.RootElement;
        ctx.NoteModel(http, b.Str("model"));
        var req = ParseRequest(b, ctx, http);
        bool stream = b.Bool("stream") ?? false;
        using var lease = await ctx.AcquireAsync(http, b.Str("model"));   // held until the response is complete
        var service = SharplightServerContext.ChatOf(lease);
        req = req with { Sampling = OpenAiApi.ParseSampling(b, ctx.DefaultSampling(http, service)) };   // the fields the request leaves out from the model's recommended sampling
        var run = service.Submit(ctx.Submit(req), http.RequestAborted);
        string id = "resp_" + Guid.NewGuid().ToString("N");
        long createdAt = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string model = SharplightServerContext.ResponseName(http, lease);

        if (stream)
        {
            await StreamResponse(http, run, b, id, createdAt, model);
            return;
        }

        var res = await run.CompleteAsync(http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddUsage(res.Usage);
        if (OpenAiApi.FailureOf(res.Choices) is { } fail)
        {
            await ApiErrors.WriteAsync(http, fail.Status, fail.Type, fail.Message, fail.Code, retryAfter: fail.RetryAfter);
            return;
        }

        var choice = res.Choices[0];
        bool incomplete = choice.Finish == FinishReason.Length;
        await HttpJson.WriteAsync(http, ResponseObject(b, id, createdAt, model, incomplete ? "incomplete" : "completed", OutputItems(choice), res.Usage,
            incomplete ? "max_output_tokens" : null));
    }

    private static async Task StreamResponse(HttpContext http, ChatRun run, JsonElement b, string id, long createdAt, string model)
    {
        var sse = new SseWriter(http);
        var items = new ResponsesStreamWriter(sse);
        items.Event("response.created", new JsonObject { ["response"] = ResponseObject(b, id, createdAt, model, "in_progress", new JsonArray(), null) });
        items.Event("response.in_progress", new JsonObject { ["response"] = ResponseObject(b, id, createdAt, model, "in_progress", new JsonArray(), null) });
        await sse.FlushAsync();

        await SsePump.PumpAsync(run.ReadAllAsync(http.RequestAborted), sse, e =>
        {
            if (e.Text is not null)
            {
                items.Text(e.Text);
            }
            else if (e.Reasoning is not null)
            {
                items.Reasoning(e.Reasoning);
            }
            else if (e.ToolCall is { } call)
            {
                items.FunctionCall(call);
            }
            else if (e.Finish is { } f)
            {
                bool failed = f is FinishReason.Error or FinishReason.Timeout or FinishReason.Cancelled;
                if (!failed)
                {
                    items.Close();
                    if (items.Output.Count == 0)
                    {
                        // An answer that produced nothing still has its (empty) message, as in the non-streaming response.
                        items.Text("");
                        items.Close();
                    }
                }

                var output = new JsonArray(items.Output.Select(o => o.DeepClone()).ToArray());
                if (failed)
                {
                    var error = new JsonObject
                    {
                        ["code"] = f == FinishReason.Timeout ? "timeout" : "server_error",
                        ["message"] = e.Failure?.Message ?? (f == FinishReason.Cancelled ? "The request was cancelled because the server is shutting down." : "Generation failed."),
                    };
                    items.Event("response.failed", new JsonObject { ["response"] = ResponseObject(b, id, createdAt, model, "failed", output, e.Usage, error: error) });
                    return false;
                }

                bool incomplete = f == FinishReason.Length;
                items.Event(incomplete ? "response.incomplete" : "response.completed", new JsonObject
                {
                    ["response"] = ResponseObject(b, id, createdAt, model, incomplete ? "incomplete" : "completed", output, e.Usage, incomplete ? "max_output_tokens" : null),
                });
            }

            return true;
        }, http.RequestAborted);
        await sse.FlushAsync();
    }
}
