using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;

namespace Sharplight.AspNetCore;

/// <summary>OpenAI-compatible endpoints: <c>/v1/chat/completions</c>, <c>/v1/completions</c>, <c>/v1/models</c>.</summary>
internal static class OpenAiApi
{
    private static readonly long Created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>Maps <c>/v1/chat/completions</c>, <c>/v1/completions</c> and <c>/v1/models</c>.</summary>
        public IEndpointRouteBuilder MapOpenAi()
        {
            var ctx = routes.ServiceProvider.GetRequiredService<SharplightServerContext>();
            routes.MapPost("/v1/chat/completions", http => ChatCompletions(http, ctx));
            routes.MapPost("/v1/completions", http => Completions(http, ctx));
            return routes;
        }
    }

    /// <summary>
    /// The OpenAI model object of <paramref name="m"/>; with <paramref name="host"/>, a loaded image generator also carries its defaults and
    /// capabilities (<c>sharplight.image_generation</c>, <see cref="ImageApi.Describe"/>). <paramref name="decisions"/> marks a decision model as
    /// llama.cpp does (<c>architecture.output_modalities</c> <c>["decisions"]</c>: serve it with <c>/v1/systemone</c>, <see cref="DecisionApi"/>);
    /// <paramref name="images"/> adds <c>"image"</c> to its <c>input_modalities</c> (a decision model whose span scorer takes images,
    /// <see cref="Scoring.ISpanScorer.SupportsImages"/>: Clef with its vision tower).
    /// </summary>
    internal static JsonNode ModelObject(ModelInfo m, ModelHost? host = null, bool decisions = false, bool images = false)
    {
        // Extension: loaded or not, and what kind (models are loaded on first use).
        var extension = new JsonObject { ["kind"] = HostedModelKindNames.Of(m.Kind), ["state"] = m.State.ToString().ToLowerInvariant(), ["resident_bytes"] = m.ResidentBytes };
        if (ImageApi.DescribeHosted(host, m.Name) is { } image)
        {
            extension["image_generation"] = image;
        }

        var o = new JsonObject { ["id"] = m.Name, ["object"] = "model", ["created"] = Created, ["owned_by"] = "sharplight" };
        if (decisions)
        {
            o["architecture"] = new JsonObject { ["input_modalities"] = images ? new JsonArray("text", "image") : new JsonArray("text"), ["output_modalities"] = new JsonArray("decisions") };
        }

        o["sharplight"] = extension;
        return o;
    }

    internal static JsonNode ModelList(SharplightServerContext ctx, HttpContext http)
    {
        var decisions = DecisionModels(ctx, http);
        return new JsonObject { ["object"] = "list", ["data"] = new JsonArray([.. ctx.ListModels(http).Select(m => ModelObject(m, ctx.Host, decisions.ContainsKey(m.Name), decisions.GetValueOrDefault(m.Name)))]) };
    }

    /// <summary>
    /// Names of the host's decision models (task kind <c>span-scoring</c> in the hosting settings, or loaded with an <see cref="Scoring.ISpanScorer"/>),
    /// under the names the request uses (its aliases, <see cref="SharplightRequestContext.Models"/>, when it has them), each with whether it takes
    /// images (only known once loaded: its span scorer's <see cref="Scoring.ISpanScorer.SupportsImages"/>; false for one that is not loaded).
    /// </summary>
    internal static Dictionary<string, bool> DecisionModels(SharplightServerContext ctx, HttpContext http)
    {
        var names = new Dictionary<string, bool>(StringComparer.Ordinal);
        if (http.RequestServices.GetService<Hosting.IModelHostManager>() is { } manager)
        {
            foreach (var m in manager.GetStatus().Models.Where(m => m.Task == Models.ModelKinds.SpanScoring))
            {
                names.TryAdd(m.Name, false);
            }
        }

        foreach (var (name, instance) in ctx.Host.LoadedInstances())
        {
            if (instance is Hosting.Loaders.ITaskClientModel task && task.FindClient<Scoring.ISpanScorer>() is { } scorer)
            {
                names[name] = scorer.SupportsImages;
            }
        }

        if (SharplightServerContext.Aliases(http, out _) is { } aliases)
        {
            return aliases.Where(alias => names.ContainsKey(alias.Value)).ToDictionary(alias => alias.Key, alias => names[alias.Value], StringComparer.Ordinal);
        }

        return names;
    }

    // ---- request parsing --------------------------------------------------------------------------------------------

    internal static SamplingOptions ParseSampling(JsonElement b, SamplingOptions d) => d with
    {
        Temperature = b.Float("temperature") ?? d.Temperature,
        TopP = b.Float("top_p") ?? d.TopP,
        TopK = b.Int("top_k") ?? d.TopK,
        MinP = b.Float("min_p") ?? d.MinP,
        RepetitionPenalty = b.Float("repeat_penalty") ?? b.Float("repetition_penalty") ?? d.RepetitionPenalty,
        PresencePenalty = b.Float("presence_penalty") ?? d.PresencePenalty,
        FrequencyPenalty = b.Float("frequency_penalty") ?? d.FrequencyPenalty,
        Seed = b.Long("seed") ?? d.Seed,
        LogitBias = ParseLogitBias(b) ?? d.LogitBias,
    };

    private static Dictionary<int, float>? ParseLogitBias(JsonElement b)
    {
        if (b.Obj("logit_bias") is not { } lb)
        {
            return null;
        }

        var d = new Dictionary<int, float>();
        foreach (var p in lb.EnumerateObject())
        {
            if (!int.TryParse(p.Name, out var id) || p.Value.ValueKind != JsonValueKind.Number)
            {
                throw ApiException.BadRequest("'logit_bias' must map token ids to numbers.", "logit_bias");
            }

            d[id] = Math.Clamp(p.Value.GetSingle(), -100f, 100f);
        }
        return d;
    }

    private static List<string> ParseStop(JsonElement b)
    {
        var res = new List<string>();
        if (b.Get("stop") is not { } s)
        {
            return res;
        }

        if (s.ValueKind == JsonValueKind.String)
        {
            res.Add(s.GetString()!);
        }
        else if (s.ValueKind == JsonValueKind.Array)
        {
            foreach (var e in s.EnumerateArray())
            {
                res.Add(e.ValueKind == JsonValueKind.String ? e.GetString()! : throw ApiException.BadRequest("'stop' must be a string or an array of strings.", "stop"));
            }
        }
        else
        {
            throw ApiException.BadRequest("'stop' must be a string or an array of strings.", "stop");
        }

        return res;
    }

    /// <summary>vLLM's <c>min_tokens</c> extension: end-of-generation and stop tokens are suppressed until this many tokens exist.</summary>
    internal static int ParseMinTokens(JsonElement b)
    {
        int min = b.Int("min_tokens") ?? 0;
        if (min < 0)
        {
            throw ApiException.BadRequest("'min_tokens' must not be negative.", "min_tokens");
        }

        int? max = b.Int("max_completion_tokens") ?? b.Int("max_tokens");
        if (max is int m && m > 0 && min > m)
        {
            throw ApiException.BadRequest("'min_tokens' must not exceed 'max_tokens'.", "min_tokens");
        }

        return min;
    }

    private static int ParseN(JsonElement b, SharplightServerOptions o)
    {
        int n = b.Int("n") ?? 1;
        if (n < 1 || n > o.MaxChoices)
        {
            throw ApiException.BadRequest($"'n' must be between 1 and {o.MaxChoices}.", "n");
        }

        return n;
    }

    internal static ImageData? ParseImageUrl(string url)
    {
        if (url.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
        {
            int comma = url.IndexOf(',');
            if (comma < 0)
            {
                throw ApiException.BadRequest("Malformed data URL.");
            }

            string meta = url[5..comma];
            return new ImageData(Base64Payload.Decode(url[(comma + 1)..]), meta.Split(';')[0], null);
        }
        return new ImageData(null, null, url);
    }

    /// <summary>
    /// OpenAI's image <c>detail</c> (<c>image_url.detail</c>, <c>input_image.detail</c>; #2115): <c>low</c>, <c>high</c>, <c>auto</c> or absent
    /// (<see cref="ImageDetail.Auto"/>), case-insensitive.
    /// </summary>
    /// <exception cref="ApiException">Another value (400).</exception>
    internal static ImageDetail ParseImageDetail(string? detail, string param) => detail?.ToLowerInvariant() switch
    {
        null or "auto" => ImageDetail.Auto,
        "low" => ImageDetail.Low,
        "high" => ImageDetail.High,
        _ => throw ApiException.BadRequest($"Unsupported image detail '{detail}' (low, high or auto).", param),
    };

    /// <summary>
    /// A <c>video_url</c> part as vLLM takes it (<c>{"url": "data:video/mp4;base64,..."}</c> or the URL as a string): the file inline as a base64
    /// data URL; remote URLs are not fetched.
    /// </summary>
    internal static VideoData ParseVideoUrl(JsonElement? part, int message)
    {
        string? url = part is { ValueKind: JsonValueKind.String } s ? s.GetString() : part?.Str("url");
        if (url is not { Length: > 0 })
        {
            throw ApiException.BadRequest("video_url.url is required.", $"messages[{message}].content");
        }

        int comma = url.IndexOf(',');
        if (!url.StartsWith("data:", StringComparison.OrdinalIgnoreCase) || comma < 0)
        {
            throw ApiException.BadRequest("video_url.url must be a base64 data URL (data:video/mp4;base64,...); video URLs are not fetched.",
                $"messages[{message}].content");
        }

        string type = url[5..comma].Split(';')[0];
        return new VideoData(Base64Payload.Decode(url[(comma + 1)..]), type.Length > 0 ? type : null);
    }

    /// <summary>
    /// Qwen's <c>use_audio_in_video</c> (top level, or in vLLM's <c>mm_processor_kwargs</c>): false keeps the audio tracks of the request's videos
    /// out of the prompt (<see cref="VideoData.UseAudio"/>); absent or true lets models that take audio in video hear them.
    /// </summary>
    internal static List<ChatTurn> ApplyAudioInVideo(JsonElement b, List<ChatTurn> messages)
    {
        bool? use = b.Bool("use_audio_in_video") ?? b.Obj("mm_processor_kwargs")?.Bool("use_audio_in_video");
        if (use != false)
        {
            return messages;
        }

        return [.. messages.Select(m => m.Parts is { } parts && parts.Any(p => p.Video is not null)
            ? m with { Parts = [.. parts.Select(p => p.Video is { } v ? p with { Video = v with { UseAudio = false } } : p)] }
            : m)];
    }

    /// <summary>An OpenAI <c>input_audio</c> part: <c>{"data": base64, "format": "wav" | "mp3" | ...}</c>.</summary>
    internal static AudioData ParseInputAudio(JsonElement? part, int message)
    {
        if (part is not { ValueKind: JsonValueKind.Object } ia || ia.Str("data") is not { Length: > 0 } data)
        {
            throw ApiException.BadRequest("input_audio.data (base64) is required.", $"messages[{message}].content");
        }

        return new AudioData(Base64Payload.Decode(data), ia.Str("format"));
    }

    private static ChatTurn ParseMessage(JsonElement m, int i)
    {
        string role = m.Str("role") ?? throw ApiException.BadRequest($"messages[{i}].role is required.", $"messages[{i}].role");
        if (role == "developer")
        {
            role = "system";
        }

        if (role is not ("system" or "user" or "assistant" or "tool" or "function"))
        {
            throw ApiException.BadRequest($"Invalid role '{role}' in messages[{i}].", $"messages[{i}].role");
        }

        string? text = null;
        List<ChatPart>? parts = null;
        if (m.Get("content") is { } c)
        {
            if (c.ValueKind == JsonValueKind.String)
            {
                text = c.GetString();
            }
            else if (c.ValueKind == JsonValueKind.Array)
            {
                parts = [];
                foreach (var p in c.EnumerateArray())
                {
                    switch (p.Str("type"))
                    {
                        case "text" or "input_text":
                            parts.Add(ChatPart.FromText(p.Str("text") ?? ""));
                            break;
                        case "image_url":
                            var iu = p.Get("image_url");
                            string? url = iu is { ValueKind: JsonValueKind.String } ? iu.Value.GetString() : iu?.Str("url");
                            parts.Add(ChatPart.FromImage(ParseImageUrl(url ?? throw ApiException.BadRequest("image_url.url is required.")) ! with
                            {
                                Detail = ParseImageDetail(iu is { ValueKind: JsonValueKind.Object } o ? o.Str("detail") : null, $"messages[{i}].content"),
                            }));
                            break;
                        case "input_audio":
                            parts.Add(ChatPart.FromAudio(ParseInputAudio(p.Get("input_audio"), i)));
                            break;
                        case "video_url":
                            parts.Add(ChatPart.FromVideo(ParseVideoUrl(p.Get("video_url"), i)));
                            break;
                        case var t:
                            throw ApiException.BadRequest($"Unsupported content part type '{t}'.", $"messages[{i}].content");
                    }
                }
            }
            else
            {
                throw ApiException.BadRequest($"messages[{i}].content must be a string or an array.", $"messages[{i}].content");
            }
        }
        List<ToolCall>? calls = null;
        foreach (var tc in m.Arr("tool_calls"))
        {
            var fn = tc.Obj("function") ?? throw ApiException.BadRequest("tool_calls[].function is required.");
            var args = fn.Get("arguments");
            string argText = args is { ValueKind: JsonValueKind.String } ? args.Value.GetString()! : args?.GetRawText() ?? "{}";
            (calls ??= []).Add(new ToolCall(tc.Str("id") ?? "call_" + Guid.NewGuid().ToString("N")[..24], fn.Str("name") ?? "", argText));
        }
        return new ChatTurn(role == "function" ? "tool" : role, text, parts, m.Str("reasoning_content") ?? m.Str("reasoning"), calls, m.Str("tool_call_id"), m.Str("name"));
    }

    internal static ToolSpec ParseTool(JsonElement t)
    {
        var fn = t.Obj("function") ?? t;
        return new ToolSpec(fn.Str("name") ?? throw ApiException.BadRequest("tools[].function.name is required.", "tools"),
            fn.Str("description"), fn.Obj("parameters")?.GetRawText(), fn.Bool("strict") ?? false);
    }

    /// <summary>
    /// The structured-output request: OpenAI <c>response_format</c> (<c>json_object</c>, <c>json_schema</c>) or the vLLM
    /// extensions <c>structured_outputs</c> / <c>guided_json</c>, <c>guided_regex</c>, <c>guided_grammar</c>, <c>guided_choice</c>.
    /// </summary>
    internal static OutputFormat? ParseOutputFormat(JsonElement b)
    {
        if (b.Obj("response_format") is { } rf)
        {
            switch (rf.Str("type"))
            {
                case "json_object":
                    return OutputFormat.JsonObject;
                case "json_schema":
                {
                    var js = rf.Obj("json_schema") ?? throw ApiException.BadRequest("response_format.json_schema is required.", "response_format");
                    return js.Get("schema") is { } schema ? OutputFormat.JsonSchema(SchemaText(schema)) : OutputFormat.JsonObject;
                }

                case null or "text":
                    break;
                case var t:
                    throw ApiException.BadRequest($"Invalid response_format type '{t}'.", "response_format");
            }
        }

        var so = b.Obj("structured_outputs");
        if ((so?.Get("json") ?? b.Get("guided_json")) is { } json)
        {
            return OutputFormat.JsonSchema(SchemaText(json));
        }

        if ((so?.Str("regex") ?? b.Str("guided_regex")) is { } regex)
        {
            return OutputFormat.Regex(regex);
        }

        if ((so?.Str("grammar") ?? b.Str("guided_grammar")) is { } grammar)
        {
            return OutputFormat.Gbnf(grammar);
        }

        if ((so?.Get("choice") ?? b.Get("guided_choice")) is { ValueKind: JsonValueKind.Array } choice)
        {
            return OutputFormat.Choice([.. choice.EnumerateArray().Select(c => c.ValueKind == JsonValueKind.String ? c.GetString()! : c.GetRawText())]);
        }

        return null;
    }

    /// <summary>A schema given as an object or as a JSON string.</summary>
    private static string SchemaText(JsonElement schema) => schema.ValueKind == JsonValueKind.String ? schema.GetString()! : schema.GetRawText();

    private static ChatRequest ParseChat(JsonElement b, SharplightServerContext ctx, HttpContext http)
    {
        var msgs = new List<ChatTurn>();
        int idx = 0;
        foreach (var m in b.Arr("messages"))
        {
            msgs.Add(ParseMessage(m, idx++));
        }

        if (msgs.Count == 0)
        {
            throw ApiException.BadRequest("'messages' must be a non-empty array.", "messages");
        }

        var tools = b.Arr("tools").Select(ParseTool).ToList();
        SharplightServerContext.CheckTools(http, tools.Select(tool => tool.Name));
        var toolChoice = ToolChoice.Auto;
        if (b.Get("tool_choice") is { } tc)
        {
            if (tc.ValueKind == JsonValueKind.String)
            {
                toolChoice = tc.GetString() switch { "none" => ToolChoice.None, "required" => ToolChoice.Required, "auto" => ToolChoice.Auto, var s => throw ApiException.BadRequest($"Invalid tool_choice '{s}'.", "tool_choice") };
            }
            else
            {
                string name = tc.Obj("function")?.Str("name") ?? tc.Str("name") ?? throw ApiException.BadRequest("tool_choice.function.name is required.", "tool_choice");
                toolChoice = ToolChoice.Function(name);
            }
        }
        Dictionary<string, object?>? kwargs = null;
        if (b.Obj("chat_template_kwargs") is { } kw)
        {
            kwargs = [];
            foreach (var kp in kw.EnumerateObject())
            {
                kwargs[kp.Name] = JsonClr.Convert(kp.Value);
            }
        }
        // reasoning_effort and chat_template_kwargs.enable_thinking are one option on the request (ChatRequest.Reasoning, #1082);
        // an explicit effort wins.
        bool? thinking = kwargs is not null && kwargs.Remove("enable_thinking", out var et) && et is bool eb ? eb : null;
        // OpenRouter's reasoning object (#2642): reasoning.effort like reasoning_effort, reasoning.max_tokens a reasoning budget
        // (ChatReasoning.MaxTokens; max_tokens then counts the answer), reasoning.enabled on / off. A budget alone keeps the template's default
        // thinking (ChatReasoning.Default, #2652): it caps a model that thinks by default and turns thinking on for none.
        var reasoningObj = b.Obj("reasoning");
        int? budget = reasoningObj?.Int("max_tokens");
        if (budget < 0)
        {
            throw ApiException.BadRequest("reasoning.max_tokens must be 0 or more.", "reasoning.max_tokens");
        }

        thinking = reasoningObj?.Bool("enabled") ?? thinking;
        var reasoning = (b.Str("reasoning_effort") ?? reasoningObj?.Str("effort"), thinking) switch
        {
            ({ Length: > 0 } effort, _) => ChatReasoning.WithEffort(effort),
            (_, false) => ChatReasoning.Off,
            (_, true) => ChatReasoning.On,
            _ => null,
        };
        reasoning = budget is not null ? (reasoning ?? ChatReasoning.Default).WithMaxTokens(budget) : reasoning;

        int top = b.Int("top_logprobs") ?? 0;
        return new ChatRequest
        {
            Messages = SharplightServerContext.WithSystemPrompt(http, ApplyAudioInVideo(b, msgs)), Tools = tools, ToolChoice = toolChoice,
            Sampling = ParseSampling(b, ctx.DefaultSampling(http)),
            MaxTokens = SharplightServerContext.MaxTokens(http, b.Int("max_completion_tokens") ?? b.Int("max_tokens"), 0),
            StopAtEog = !(b.Bool("ignore_eos") ?? false), SkipSpecialTokens = b.Bool("skip_special_tokens") ?? true, MinTokens = ParseMinTokens(b),
            StopStrings = ParseStop(b), N = ParseN(b, ctx.Options),
            Priority = b.Int("priority") ?? 0, Timeout = ctx.RequestTimeout(http),
            Reasoning = reasoning, ResponseFormat = ParseOutputFormat(b)?.WithPromptHint(ctx.ResponseFormatHint(http, b.Bool("response_format_hint"))),
            Tenant = SharplightServerContext.TenantOf(http, b.Str("user")),
            CachePartition = SharplightServerContext.CachePartition(http), CacheSalt = ctx.CacheSalt(http, b.Str("cache_salt")),
            Logprobs = b.Bool("logprobs") ?? false, TopLogprobs = Math.Clamp(top, 0, 20),
            TemplateContext = kwargs,
            // vLLM's extension (#2281): continue the trailing assistant message instead of opening a new turn (add_generation_prompt is implied off).
            ContinueFinalMessage = b.Bool("continue_final_message") ?? false,
        };
    }

    // ---- chat completions -------------------------------------------------------------------------------------------

    private const string CancelledMessage = "The request was cancelled because the server is shutting down.";

    private static string FinishName(FinishReason r) => r switch
    {
        FinishReason.Length => "length", FinishReason.ToolCalls => "tool_calls", FinishReason.Stop => "stop",
        _ => throw new InvalidOperationException($"A generation that ended with {r} is an error, not an answer."),
    };

    private static JsonObject UsageJson(GenerationUsage u) => new()
    {
        ["prompt_tokens"] = u.PromptTokens, ["completion_tokens"] = u.CompletionTokens, ["total_tokens"] = u.TotalTokens,
        ["prompt_tokens_details"] = new JsonObject { ["cached_tokens"] = u.CachedTokens },
        ["completion_tokens_details"] = new JsonObject { ["reasoning_tokens"] = u.ReasoningTokens },
    };

    private static JsonObject ToolCallJson(ToolCall c, int? index = null)
    {
        var o = new JsonObject();
        if (index is int i)
        {
            o["index"] = i;
        }

        o["id"] = c.Id;
        o["type"] = "function";
        o["function"] = new JsonObject { ["name"] = c.Name, ["arguments"] = c.ArgumentsJson };
        return o;
    }

    private static JsonObject ChatLogprobs(IEnumerable<TokenLogprob> lps)
    {
        var arr = new JsonArray();
        foreach (var lp in lps)
        {
            arr.Add((JsonNode)new JsonObject
            {
                ["token"] = lp.Text, ["logprob"] = lp.Logprob, ["bytes"] = Bytes(lp.Text),
                ["top_logprobs"] = new JsonArray(lp.TopAlternatives.Select(a => (JsonNode)new JsonObject { ["token"] = a.Text, ["logprob"] = a.Logprob, ["bytes"] = Bytes(a.Text) }).ToArray()),
            });
        }

        return new JsonObject { ["content"] = arr };
    }

    private static JsonArray Bytes(string s) => new(Encoding.UTF8.GetBytes(s).Select(x => (JsonNode)(int)x).ToArray());

    private static async Task ChatCompletions(HttpContext http, SharplightServerContext ctx)
    {
        using var doc = await HttpJson.ReadBodyAsync(http, ctx.Options.MaxRequestBodyBytes);
        var b = doc.RootElement;
        ctx.NoteModel(http, b.Str("model"));
        var req = ParseChat(b, ctx, http);
        bool stream = b.Bool("stream") ?? false;
        bool includeUsage = b.Obj("stream_options")?.Bool("include_usage") ?? false;
        var audio = ChatAudioOutput.Parse(b, stream, req.N);
        if (audio is not null)
        {
            ChatAudioOutput.CheckAllowed(http);
        }

        using var lease = await ctx.AcquireAsync(http, b.Str("model"));   // held until the response is complete
        var chat = SharplightServerContext.ChatOf(lease);
        req = req with { Sampling = ParseSampling(b, ctx.DefaultSampling(http, chat)) };   // the fields the request leaves out from the model's recommended sampling
        using var speaker = audio is null ? null : await ChatAudioOutput.AcquireAsync(http, ctx, audio, chat);
        var run = chat.Submit(ctx.Submit(ChatAudioOutput.Attach(req, speaker)), http.RequestAborted);
        string id = "chatcmpl-" + Guid.NewGuid().ToString("N")[..24];
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

        if (stream)
        {
            var sse = new SseWriter(http);
            var chunks = new OpenAiChunkWriter(sse, id, "chat.completion.chunk", created, SharplightServerContext.ResponseName(http, lease), includeUsage);
            await StreamChat(http, run, req, sse, chunks, includeUsage, speaker);
            return;
        }

        var res = await run.CompleteAsync(http.RequestAborted);
        SharplightRequestFeature.Of(http)?.AddUsage(res.Usage);
        if (FailureOf(res.Choices) is { } fail)
        {
            await ApiErrors.WriteAsync(http, fail.Status, fail.Type, fail.Message, fail.Code, retryAfter: fail.RetryAfter);
            return;
        }

        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["id"] = id,
            ["object"] = "chat.completion",
            ["created"] = created,
            ["model"] = SharplightServerContext.ResponseName(http, lease),
            ["choices"] = await ChatChoicesJson(res.Choices, req.Logprobs, speaker, http.RequestAborted),
            ["usage"] = UsageJson(res.Usage),
        });
    }

    private static async Task<JsonArray> ChatChoicesJson(IReadOnlyList<ChatChoice> choices, bool withLogprobs, ChatAudioOutput.Speaker? speaker, CancellationToken cancellationToken)
    {
        var result = new JsonArray();
        foreach (var c in choices)
        {
            var message = new JsonObject { ["role"] = "assistant", ["content"] = c.Text.Length == 0 && c.ToolCalls.Count > 0 ? null : c.Text };
            if (speaker is not null && await ChatAudioOutput.SpeakAsync(speaker, c.Text, cancellationToken) is { } spoken)
            {
                // As OpenAI answers audio requests: the text is the audio's transcript, content stays null.
                message["content"] = null;
                message["audio"] = spoken;
            }

            if (c.Reasoning is not null)
            {
                message["reasoning_content"] = c.Reasoning;
            }

            if (c.ToolCalls.Count > 0)
            {
                message["tool_calls"] = new JsonArray(c.ToolCalls.Select(t => (JsonNode)ToolCallJson(t)).ToArray());
            }

            result.Add((JsonNode)new JsonObject
            {
                ["index"] = c.Index,
                ["message"] = message,
                ["logprobs"] = withLogprobs ? ChatLogprobs(c.Logprobs) : null,
                ["finish_reason"] = FinishName(c.Finish),
            });
        }

        return result;
    }

    /// <summary>Streams a chat run as server-sent events; the usage chunk reports the prompt once and the completion tokens of all choices.</summary>
    private static async Task StreamChat(HttpContext http, ChatRun run, ChatRequest req, SseWriter sse, OpenAiChunkWriter chunks, bool includeUsage, ChatAudioOutput.Speaker? speaker)
    {
        for (int i = 0; i < req.N; i++)
        {
            chunks.Delta(i, null, null, new JsonObject { ["role"] = "assistant", ["content"] = speaker is null ? "" : null });
        }

        var toolIndex = new Dictionary<int, int>();
        int finished = 0;
        int completion = 0;
        int reasoningTokens = 0;
        GenerationUsage first = default;
        string? audioId = speaker is null ? null : ChatAudioOutput.NewId();
        bool spoke = false;
        IAsyncEnumerable<object> events = speaker is null ? run.ReadAllAsync(http.RequestAborted) : ChatAudioOutput.InterleaveAsync(run.ReadAllAsync(http.RequestAborted), speaker, http.RequestAborted);
        bool complete = await SsePump.PumpAsync(events, sse, item =>
        {
            if (item is ChatAudioOutput.AudioChunk chunk)
            {
                using var audioChunk = chunk.Audio;
                spoke = true;
                chunks.Delta(0, null, null, new JsonObject
                {
                    ["audio"] = new JsonObject { ["id"] = audioId, ["data"] = ServerBuffers.Pcm16Base64(http, chunk.Audio.Samples.Span), ["sample_rate"] = chunk.Audio.SampleRate },
                });
                return true;
            }

            var e = (ChatEvent)item;
            if (e.Text is not null && audioId is not null)
            {
                // Audio requests carry the text as the audio's transcript (OpenAI's stream shape).
                chunks.Delta(e.Index, null, null, new JsonObject { ["audio"] = new JsonObject { ["id"] = audioId, ["transcript"] = e.Text } });
            }
            else if (e.Text is not null)
            {
                chunks.Delta(e.Index, "content", e.Text);
            }
            else if (e.Reasoning is not null)
            {
                chunks.Delta(e.Index, "reasoning_content", e.Reasoning);
            }
            else if (e.ToolCall is not null)
            {
                int k = toolIndex.GetValueOrDefault(e.Index);
                toolIndex[e.Index] = k + 1;
                chunks.Delta(e.Index, null, null, new JsonObject { ["tool_calls"] = new JsonArray(ToolCallJson(e.ToolCall, k)) });
            }
            else if (e.Logprobs is not null && req.Logprobs)
            {
                chunks.Delta(e.Index, null, null, logprobs: ChatLogprobs(e.Logprobs));
            }
            else if (e.Finish is { } f)
            {
                if (f is FinishReason.Error or FinishReason.Timeout or FinishReason.Cancelled)
                {
                    WriteStreamFailure(sse, f, e.Failure?.Message);
                    return false;
                }

                if (spoke)
                {
                    chunks.Delta(e.Index, null, null, new JsonObject { ["audio"] = new JsonObject { ["id"] = audioId, ["expires_at"] = ChatAudioOutput.ExpiresAt() } });
                }

                chunks.Delta(e.Index, null, null, finish: FinishName(f));
                completion += e.Usage?.CompletionTokens ?? 0;
                reasoningTokens += e.Usage?.ReasoningTokens ?? 0;
                if (finished++ == 0)
                {
                    first = e.Usage ?? default;
                }
            }

            return true;
        }, http.RequestAborted);
        if (complete)
        {
            if (includeUsage)
            {
                chunks.Usage(UsageJson(new GenerationUsage(first.PromptTokens, completion, first.CachedTokens) { ReasoningTokens = reasoningTokens }));
            }

            sse.Raw("data: [DONE]\n\n");
        }

        await sse.FlushAsync();
    }

    /// <summary>Ends a stream with an error event (a stream already started cannot change its HTTP status).</summary>
    private static void WriteStreamFailure(SseWriter sse, FinishReason reason, string? message)
    {
        sse.Data(ApiErrors.Body(false, reason == FinishReason.Timeout ? "timeout" : "server_error",
            message ?? (reason == FinishReason.Cancelled ? CancelledMessage : "generation failed")));
    }

    internal static (int Status, string Type, string Message, string? Code, int? RetryAfter)? FailureOf(IReadOnlyList<ChatChoice> choices)
    {
        foreach (var c in choices)
        {
            if (c.Finish == FinishReason.Timeout)
            {
                return (504, "timeout", c.Failure?.Message ?? "The request timed out.", null, null);
            }

            if (c.Finish == FinishReason.Error && c.Failure is DeviceLostException)
            {
                // The model is reloaded on a reopened device by the next request: worth a retry, unlike a failed generation. Same code and
                // Retry-After as a loss raised before the generation (ApiErrors.WriteAsync(DeviceLostException), #756).
                return (503, "server_error", c.Failure?.Message ?? "The model's device was lost.", "device_lost", 2);
            }

            if (c.Finish == FinishReason.Error)
            {
                return (500, "server_error", c.Failure?.Message ?? "Generation failed.", null, null);
            }

            if (c.Finish == FinishReason.Cancelled)
            {
                return (503, "server_error", c.Failure?.Message ?? CancelledMessage, null, null);
            }
        }
        return null;
    }

    // ---- legacy completions -----------------------------------------------------------------------------------------

    private static JsonObject TextLogprobs(IEnumerable<TokenLogprob> lps)
    {
        var tokens = new JsonArray();
        var lp = new JsonArray();
        var top = new JsonArray();
        var offs = new JsonArray();
        int off = 0;
        foreach (var t in lps)
        {
            tokens.Add((JsonNode)t.Text);
            lp.Add((JsonNode)t.Logprob);
            offs.Add((JsonNode)off);
            off += t.Text.Length;
            var d = new JsonObject();
            foreach (var a in t.TopAlternatives)
            {
                d[a.Text] = a.Logprob;
            }

            top.Add((JsonNode)d);
        }
        return new JsonObject { ["tokens"] = tokens, ["token_logprobs"] = lp, ["top_logprobs"] = top, ["text_offset"] = offs };
    }

    /// <summary>The legacy <c>prompt</c>: a string, a list of token ids or a single-element list of strings.</summary>
    private static (string? Text, int[]? Tokens) ParseCompletionPrompt(JsonElement body)
    {
        var prompt = body.Get("prompt") ?? throw ApiException.BadRequest("'prompt' is required.", "prompt");
        if (prompt.ValueKind == JsonValueKind.String)
        {
            return (prompt.GetString(), null);
        }

        if (prompt.ValueKind != JsonValueKind.Array)
        {
            throw ApiException.BadRequest("'prompt' must be a string or an array.", "prompt");
        }

        var items = prompt.EnumerateArray().ToList();
        if (items.Count > 0 && items.All(x => x.ValueKind == JsonValueKind.Number))
        {
            return (null, [.. items.Select(x => x.GetInt32())]);
        }

        if (items.Count == 1 && items[0].ValueKind == JsonValueKind.String)
        {
            return (items[0].GetString(), null);
        }

        throw ApiException.BadRequest("'prompt' must be a string, a list of token ids or a single-element list of strings (batched prompts are not supported).", "prompt");
    }

    private static async Task Completions(HttpContext http, SharplightServerContext ctx)
    {
        using var doc = await HttpJson.ReadBodyAsync(http, ctx.Options.MaxRequestBodyBytes);
        var b = doc.RootElement;
        ctx.NoteModel(http, b.Str("model"));
        var (prompt, tokens) = ParseCompletionPrompt(b);
        int? lpCount = b.Int("logprobs");
        var req = new CompletionRequest
        {
            Prompt = prompt, PromptTokens = tokens, Sampling = ParseSampling(b, ctx.DefaultSampling(http)),
            MaxTokens = SharplightServerContext.MaxTokens(http, b.Int("max_tokens"), 16), StopStrings = ParseStop(b), N = ParseN(b, ctx.Options),
            StopAtEog = !(b.Bool("ignore_eos") ?? false), SkipSpecialTokens = b.Bool("skip_special_tokens") ?? true, MinTokens = ParseMinTokens(b),
            Priority = b.Int("priority") ?? 0, Timeout = ctx.RequestTimeout(http),
            Logprobs = lpCount is > 0, TopLogprobs = Math.Clamp(lpCount ?? 0, 0, 20), ResponseFormat = ParseOutputFormat(b),
            Tenant = SharplightServerContext.TenantOf(http, b.Str("user")), CachePartition = SharplightServerContext.CachePartition(http),
            CacheSalt = ctx.CacheSalt(http, b.Str("cache_salt")),
        };
        bool stream = b.Bool("stream") ?? false;
        bool echo = (b.Bool("echo") ?? false) && prompt is not null;
        bool includeUsage = b.Obj("stream_options")?.Bool("include_usage") ?? false;
        using var lease = await ctx.AcquireAsync(http, b.Str("model"));
        var service = SharplightServerContext.ChatOf(lease);
        req = req with { Sampling = ParseSampling(b, ctx.DefaultSampling(http, service)) };
        var run = service.Submit(ctx.Submit(req), http.RequestAborted);
        string id = "cmpl-" + Guid.NewGuid().ToString("N")[..24];
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string model = SharplightServerContext.ResponseName(http, lease);

        if (!stream)
        {
            var res = await run.CompleteAsync(http.RequestAborted);
            SharplightRequestFeature.Of(http)?.AddUsage(res.Usage);
            if (FailureOf(res.Choices) is { } fail)
            {
                await ApiErrors.WriteAsync(http, fail.Status, fail.Type, fail.Message, fail.Code, retryAfter: fail.RetryAfter);
                return;
            }
            var choices = new JsonArray(res.Choices.Select(c => (JsonNode)new JsonObject
            {
                ["text"] = (echo ? prompt : "") + c.Text, ["index"] = c.Index,
                ["logprobs"] = req.Logprobs ? TextLogprobs(c.Logprobs) : null, ["finish_reason"] = FinishName(c.Finish),
            }).ToArray());
            await HttpJson.WriteAsync(http, new JsonObject
            {
                ["id"] = id, ["object"] = "text_completion", ["created"] = created, ["model"] = model, ["choices"] = choices, ["usage"] = UsageJson(res.Usage),
            });
            return;
        }

        var sse = new SseWriter(http);
        var chunks = new OpenAiChunkWriter(sse, id, "text_completion", created, model, includeUsage);
        await StreamCompletion(http, run, req, sse, chunks, echo ? prompt : null, includeUsage);
    }

    /// <summary>Streams a completion run as server-sent events; <paramref name="echoedPrompt"/> is sent first for every choice when not null.</summary>
    private static async Task StreamCompletion(HttpContext http, ChatRun run, CompletionRequest req, SseWriter sse, OpenAiChunkWriter chunks, string? echoedPrompt, bool includeUsage)
    {
        if (echoedPrompt is not null)
        {
            for (int i = 0; i < req.N; i++)
            {
                chunks.Text(i, echoedPrompt);
            }
        }

        int completion = 0;
        GenerationUsage first = default;
        bool any = false;
        bool complete = await SsePump.PumpAsync(run.ReadAllAsync(http.RequestAborted), sse, e =>
        {
            if (e.Text is not null)
            {
                chunks.Text(e.Index, e.Text);
            }
            else if (e.Logprobs is not null && req.Logprobs)
            {
                chunks.Text(e.Index, "", logprobs: TextLogprobs(e.Logprobs));
            }
            else if (e.Finish is { } f)
            {
                if (f is FinishReason.Error or FinishReason.Timeout or FinishReason.Cancelled)
                {
                    WriteStreamFailure(sse, f, e.Failure?.Message);
                    return false;
                }

                chunks.Text(e.Index, "", FinishName(f));
                completion += e.Usage?.CompletionTokens ?? 0;
                if (!any)
                {
                    first = e.Usage ?? default;
                    any = true;
                }
            }

            return true;
        }, http.RequestAborted);
        if (complete)
        {
            if (includeUsage)
            {
                chunks.Usage(UsageJson(new GenerationUsage(first.PromptTokens, completion, first.CachedTokens)));
            }

            sse.Raw("data: [DONE]\n\n");
        }

        await sse.FlushAsync();
    }
}
