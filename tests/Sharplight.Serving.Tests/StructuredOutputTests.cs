using System.Net;
using System.Text.Json;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Structured outputs end to end: OpenAI <c>response_format</c>, vLLM guided decoding, forced and strict tool calls and the
/// Anthropic equivalents. The fake model follows its script while the grammar allows it and otherwise falls back to the
/// lowest allowed token, so a script that violates the format shows that the mask, not the model, guarantees the result.
/// </summary>
public class StructuredOutputTests
{
    private const string CitySchema = """{"type":"object","properties":{"city":{"type":"string","maxLength":8}},"required":["city"],"additionalProperties":false}""";

    private const string SchemaFormat = ""","response_format":{"type":"json_schema","json_schema":{"name":"c","schema":""" + CitySchema + "}}";

    /// <param name="reasoning">Use the test template with its think block (else one without, so fallbacks never open a block).</param>
    private static async Task<ApiHost> Host(bool reasoning = false)
    {
        var h = await ApiHost.Create(
            template: reasoning ? ApiHost.Template : ApiHost.Template.Replace("<think>\n\n</think>\n\n", ""),
            mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300, ToolFormats = [ToolCallFormats.Hermes] });
        h.Decoder.Bias = FallbackPreference();
        return h;
    }

    /// <summary>What the fake model says when its script is masked: close structures early, avoid blanks and control bytes.</summary>
    private static float[] FallbackPreference()
    {
        var bias = new float[new FakeTokenizer().VocabSize];
        for (int t = 0; t < bias.Length; t++)
        {
            bias[t] = t switch
            {
                '{' or '}' or ']' => 5,
                '"' => 4,
                >= 'a' and <= 'z' or >= '0' and <= '9' => 3,
                ':' or '[' => 2,
                FakeTokenizer.Eos => 1,
                '<' or '/' or '>' or '_' => -1,
                ' ' or '\t' or '\n' or '\r' => -3,
                _ => -5,
            };
        }

        return bias;
    }

    private static string Chat(string extra) => $$"""{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"max_tokens":300,"temperature":0{{extra}}}""";

    private static string Content(JsonElement body) => body.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;

    private static void AssertCity(string json)
    {
        using var doc = JsonDocument.Parse(json);
        Assert.Equal(JsonValueKind.String, doc.RootElement.GetProperty("city").ValueKind);
        Assert.Single(doc.RootElement.EnumerateObject());
    }

    [Fact]
    public async Task JsonSchema_ValidOutputPassesThroughUnchanged()
    {
        await using var h = await Host();
        h.Decoder.Script("""{"city": "Paris"}""");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("""{"city": "Paris"}""", Content(body));
    }

    [Fact]
    public async Task JsonSchema_InvalidOutputIsForcedIntoTheSchema()
    {
        await using var h = await Host();
        h.Decoder.Script("""Sure! Here it is: {"town": 42}""");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        Assert.Equal(HttpStatusCode.OK, status);
        AssertCity(Content(body));
        Assert.Equal("stop", body.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
    }

    [Fact]
    public async Task JsonObject_Streaming()
    {
        await using var h = await Host();
        h.Decoder.Script("""Answer: {"a": [1, true]}""");
        var events = await h.PostSse("/v1/chat/completions", Chat(""","stream":true,"response_format":{"type":"json_object"}"""));
        string text = string.Concat(events.Where(e => e.Data != "[DONE]")
            .Select(e => JsonDocument.Parse(e.Data).RootElement.GetProperty("choices")[0].GetProperty("delta"))
            .Where(d => d.TryGetProperty("content", out var c) && c.ValueKind == JsonValueKind.String)
            .Select(d => d.GetProperty("content").GetString()));
        using var doc = JsonDocument.Parse(text);
        Assert.Equal(JsonValueKind.Object, doc.RootElement.ValueKind);
    }

    [Fact]
    public async Task ReasoningStaysFree_AnswerIsConstrained()
    {
        await using var h = await Host(reasoning: true);
        h.Decoder.Script("""<think>maybe {"city": 1}?</think>{"city":"Rome"}""");
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        var msg = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("""{"city":"Rome"}""", msg.GetProperty("content").GetString());
        Assert.Contains("maybe", msg.GetProperty("reasoning_content").GetString());
    }

    /// <summary>A Gemma 4-style template (#693): the model may open the thought channel <c>&lt;|channel&gt;thought</c> … <c>&lt;channel|&gt;</c>.</summary>
    private const string Gemma4Template =
        "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}" +
        "{% if add_generation_prompt %}<|turn>model\n\u0001{% endif %}{# '<|channel>thought\\n' + thinking_text + '\\n<channel|>' #}";

    [Fact]
    public async Task Gemma4ThoughtChannel_IsReasoning_AnswerIsConstrained()
    {
        await using var h = await ApiHost.Create(template: Gemma4Template, mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300 });
        h.Decoder.Bias = FallbackPreference();
        h.Decoder.Script("<|channel>thought\nmaybe {\"city\": 1}?\n<channel|>{\"city\":\"Rome\"}");
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        var msg = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("""{"city":"Rome"}""", msg.GetProperty("content").GetString());
        Assert.Equal("""maybe {"city": 1}?""", msg.GetProperty("reasoning_content").GetString());
    }

    /// <summary>
    /// #753: a JSON answer may come inside a Markdown fence, as llama.cpp's chat parsers allow (Gemma 4 writes <c>```json</c> first); the
    /// grammar lets the model write it and the content is the bare JSON value, streamed or not.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gemma4_FencedJsonAnswer_IsAllowed_AndTheFenceIsStripped(bool stream)
    {
        await using var h = await ApiHost.Create(template: Gemma4Template, mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300 });
        h.Decoder.Bias = FallbackPreference();
        h.Decoder.Script("<|channel>thought\nCity?\n<channel|>```json\n{\"city\": \"Rome\"}\n```");
        string content;
        if (stream)
        {
            var events = await h.PostSse("/v1/chat/completions", Chat(SchemaFormat + ""","stream":true"""));
            content = string.Concat(events.Where(e => e.Data != "[DONE]")
                .Select(e => JsonDocument.Parse(e.Data).RootElement.GetProperty("choices")[0].GetProperty("delta"))
                .Where(d => d.TryGetProperty("content", out var c) && c.ValueKind == JsonValueKind.String)
                .Select(d => d.GetProperty("content").GetString()));
        }
        else
        {
            var (_, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
            content = Content(body);
        }

        Assert.Equal("""{"city": "Rome"}""", content);
    }

    [Theory]
    [InlineData("```\n{\"city\": \"Rome\"}```", """{"city": "Rome"}""")]
    // Text after the closing fence is masked: the grammar ends the answer there.
    [InlineData("```json\n{\"city\": \"Rome\"}\n```\nDone.", """{"city": "Rome"}""")]
    public async Task FencedJsonAnswer_EveryTemplate(string script, string expected)
    {
        await using var h = await Host();
        h.Decoder.Script(script);
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        Assert.Equal(expected, Content(body));
    }

    [Fact]
    public async Task FenceIsOnlyForJson_ChoiceAndCompletionsStayExact()
    {
        await using var h = await Host();
        h.Decoder.Script("```\nyes\n```");
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat(""","structured_outputs":{"choice":["yes","no"]}"""));
        Assert.Contains(Content(body), new[] { "yes", "no" });
    }

    [Fact]
    public async Task Gemma4ThoughtChannel_IsReasoningContent()
    {
        await using var h = await ApiHost.Create(template: Gemma4Template, mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300 });
        h.Decoder.Script("<|channel>thought\nThe user is asking for 17 * 3. The result is 51.<channel|>17 * 3 = 51");
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat(""));
        var msg = body.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("17 * 3 = 51", msg.GetProperty("content").GetString());
        Assert.Equal("The user is asking for 17 * 3. The result is 51.", msg.GetProperty("reasoning_content").GetString());
    }

    [Theory]
    [InlineData(""","guided_regex":"[0-9]{3}-[a-z]{2}" """, @"^[0-9]{3}-[a-z]{2}$")]
    [InlineData(""","guided_choice":["yes","no"]""", "^(yes|no)$")]
    [InlineData(""","structured_outputs":{"grammar":"root ::= \"A\" [0-9]{1,3} \".\""}""", @"^A[0-9]{1,3}\.$")]
    [InlineData(""","structured_outputs":{"regex":"x+"}""", "^x+$")]
    public async Task GuidedDecoding_VllmExtensions(string extra, string expected)
    {
        await using var h = await Host();
        h.Decoder.Script("123-ab and more");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat(extra));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Matches(expected, Content(body));
    }

    [Fact]
    public async Task Completions_GuidedRegex()
    {
        await using var h = await Host();
        h.Decoder.Script("12345");
        var (status, body) = await h.PostJson("/v1/completions", """{"model":"fake-model","prompt":"x\u0001","max_tokens":20,"temperature":0,"guided_regex":"[0-9]{3}"}""");
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("123", body.GetProperty("choices")[0].GetProperty("text").GetString());
    }

    [Theory]
    [InlineData(""","guided_regex":"(" """)]
    [InlineData(""","response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{"$ref":"http://x/y"}}}""")]
    [InlineData(""","response_format":{"type":"xml"}""")]
    public async Task InvalidFormats_AreBadRequests(string extra)
    {
        await using var h = await Host();
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat(extra));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("invalid_request_error", body.GetProperty("error").GetProperty("type").GetString());
    }

    private const string WeatherTool = """{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string","maxLength":8}},"required":["city"]}}}""";

    [Fact]
    public async Task RequiredToolChoice_ForcesAValidCall()
    {
        await using var h = await Host();
        h.Decoder.Script("I would rather chat.");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{WeatherTool}}],"tool_choice":"required" """));
        Assert.Equal(HttpStatusCode.OK, status);
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var fn = choice.GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function");
        Assert.Equal("get_weather", fn.GetProperty("name").GetString());
        AssertCity(fn.GetProperty("arguments").GetString()!);
    }

    /// <summary>
    /// #2725: a named tool choice ("call exactly this function") ends after one call, "required" may make several. SmolLM2-135M began the
    /// same call again after a complete one and ran into the token limit (finish "length") while more calls were allowed.
    /// </summary>
    [Theory]
    [InlineData("""{"type":"function","function":{"name":"get_weather"}}""", 1)]
    [InlineData("\"required\"", 2)]
    public async Task NamedToolChoice_MakesExactlyOneCall(string toolChoice, int calls)
    {
        await using var h = await Host();
        const string Call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Vienna\"}}\n</tool_call>";
        h.Decoder.Script(Call + "\n" + Call);
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{WeatherTool}}],"tool_choice":{{toolChoice}}"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var made = choice.GetProperty("message").GetProperty("tool_calls");
        Assert.Equal(calls, made.GetArrayLength());
        Assert.All(made.EnumerateArray(), c => Assert.Equal("get_weather", c.GetProperty("function").GetProperty("name").GetString()));
    }

    [Fact]
    public async Task StrictTool_TextAnswerStaysFree_CallIsConstrained()
    {
        await using var h = await Host();
        string strictTool = WeatherTool.Replace("\"name\":\"get_weather\",", "\"name\":\"get_weather\",\"strict\":true,");
        h.Decoder.Script("No call needed.");
        var (_, free) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{strictTool}}]"""));
        Assert.Equal("No call needed.", Content(free));

        h.Decoder.Script("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"town\": 7}}\n</tool_call>");
        var (_, called) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{strictTool}}]"""));
        var fn = called.GetProperty("choices")[0].GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function");
        AssertCity(fn.GetProperty("arguments").GetString()!);
    }

    private static int PromptTokens(JsonElement body) => body.GetProperty("usage").GetProperty("prompt_tokens").GetInt32();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ResponseFormatHint_Off_RendersThePlainPrompt(bool systemMessage)
    {
        await using var h = await Host();
        IReadOnlyList<ChatTurn> messages = systemMessage ? [new("system", "Be brief."), new("user", "hi")] : [new("user", "hi")];
        var format = OutputFormat.JsonSchema(CitySchema);
        string plain = h.Model.BuildPrompt(new ChatRequest { Messages = messages }).Text;
        string off = h.Model.BuildPrompt(new ChatRequest { Messages = messages, ResponseFormat = format.WithPromptHint(false) }).Text;
        string on = h.Model.BuildPrompt(new ChatRequest { Messages = messages, ResponseFormat = format }).Text;
        string jsonModeOff = h.Model.BuildPrompt(new ChatRequest { Messages = messages, ResponseFormat = OutputFormat.JsonObject.WithPromptHint(false) }).Text;
        Assert.Equal(plain, off);
        Assert.Equal(plain, jsonModeOff);
        Assert.Contains(format.PromptHint!, on);
        Assert.Contains(CitySchema, on);
    }

    [Fact]
    public async Task ResponseFormatHint_ModelDefaultOff_RequestCanTurnItOn()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model", ResponseFormatHint = false });
        IReadOnlyList<ChatTurn> messages = [new("user", "hi")];
        string plain = h.Model.BuildPrompt(new ChatRequest { Messages = messages }).Text;
        Assert.Equal(plain, h.Model.BuildPrompt(new ChatRequest { Messages = messages, ResponseFormat = OutputFormat.JsonObject }).Text);
        Assert.Contains(OutputFormat.JsonObject.PromptHint!,
            h.Model.BuildPrompt(new ChatRequest { Messages = messages, ResponseFormat = OutputFormat.JsonObject.WithPromptHint(true) }).Text);
    }

    [Fact]
    public async Task ResponseFormatHint_RequestField_PromptEqualsPlain_OutputStillMatchesTheSchema()
    {
        await using var h = await Host();
        h.Decoder.Script("plain");
        var (_, plain) = await h.PostJson("/v1/chat/completions", Chat(""));
        h.Decoder.Script("""Sure! Here it is: {"town": 42}""");
        var (_, hinted) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        h.Decoder.Script("""Sure! Here it is: {"town": 42}""");
        var (status, off) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat + ""","response_format_hint":false"""));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal(PromptTokens(plain), PromptTokens(off));
        Assert.True(PromptTokens(hinted) > PromptTokens(plain));
        AssertCity(Content(off));
    }

    [Fact]
    public async Task ResponseFormatHint_ServerDefault_AndPerRequestOverride()
    {
        await using var h = await ApiHost.Create(o => o.ResponseFormatHint = false, template: ApiHost.Template.Replace("<think>\n\n</think>\n\n", ""),
            mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300 });
        h.Decoder.Bias = FallbackPreference();
        h.Decoder.Script("plain");
        var (_, plain) = await h.PostJson("/v1/chat/completions", Chat(""));
        h.Decoder.Script("""{"town": 42}""");
        var (_, off) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat));
        h.Decoder.Script("""{"town": 42}""");
        var (_, on) = await h.PostJson("/v1/chat/completions", Chat(SchemaFormat + ""","response_format_hint":true"""));
        Assert.Equal(PromptTokens(plain), PromptTokens(off));
        Assert.True(PromptTokens(on) > PromptTokens(plain));
        AssertCity(Content(off));
        AssertCity(Content(on));

        // Anthropic's output_format follows the same default.
        string messages = """{"model":"fake-model","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":"hi"}]""";
        h.Decoder.Script("plain");
        var (_, plainMessage) = await h.PostJson("/v1/messages", messages + "}");
        h.Decoder.Script("""{"town": 42}""");
        var (_, formatted) = await h.PostJson("/v1/messages", messages + ""","output_format":{"type":"json_schema","schema":""" + CitySchema + "}}");
        Assert.Equal(plainMessage.GetProperty("usage").GetProperty("input_tokens").GetInt32(), formatted.GetProperty("usage").GetProperty("input_tokens").GetInt32());
        AssertCity(formatted.GetProperty("content").EnumerateArray().Single(c => c.GetProperty("type").GetString() == "text").GetProperty("text").GetString()!);
    }

    [Fact]
    public async Task Anthropic_ToolChoiceAnyAndOutputFormat()
    {
        await using var h = await Host();
        h.Decoder.Script("plain words");
        var (_, body) = await h.PostJson("/v1/messages", """
            {"model":"fake-model","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":"hi"}],
             "tools":[{"name":"get_weather","input_schema":{"type":"object","properties":{"city":{"type":"string","maxLength":8}},"required":["city"]}}],
             "tool_choice":{"type":"any"}}
            """);
        var use = body.GetProperty("content").EnumerateArray().Single(c => c.GetProperty("type").GetString() == "tool_use");
        Assert.Equal("get_weather", use.GetProperty("name").GetString());
        Assert.Equal(JsonValueKind.String, use.GetProperty("input").GetProperty("city").ValueKind);

        var (_, formatted) = await h.PostJson("/v1/messages",
            """{"model":"fake-model","max_tokens":300,"temperature":0,"messages":[{"role":"user","content":"hi"}],"output_format":{"type":"json_schema","schema":""" + CitySchema + "}}");
        var text = formatted.GetProperty("content").EnumerateArray().Single(c => c.GetProperty("type").GetString() == "text");
        AssertCity(text.GetProperty("text").GetString()!);
    }

    [Fact]
    public void LongStrings_KeepTheStateSpaceFlat()
    {
        // Right recursion is executed as a tail call: a 5000-character string revisits the same few states.
        var rt = new GrammarRuntime(Grammar.JsonObject);
        var state = rt.Advance(rt.Initial, "{\"text\": \""u8);
        for (int i = 0; i < 5000; i++)
        {
            state = rt.Advance(state, (byte)('a' + (i % 26)));
        }

        state = rt.Advance(state, "\"}"u8);
        Assert.True(state.Accepting);
        Assert.True(rt.StateCount < 60, $"{rt.StateCount} states");
    }
}
