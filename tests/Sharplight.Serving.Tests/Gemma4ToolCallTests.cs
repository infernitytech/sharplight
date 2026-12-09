using System.Net;
using System.Text;
using System.Text.Json;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Gemma 4's tool calls (#703): <c>&lt;|tool_call&gt;call:NAME{key:value}&lt;tool_call|&gt;</c> with <c>&lt;|"|&gt;</c>-delimited strings and bare keys,
/// detected from the template, converted to JSON, ending the thought channel when the model starts a call inside it, and constrained by
/// the tool's schema under forced and strict tool choice.
/// </summary>
public class Gemma4ToolCallTests
{
    private const string Q = Gemma4Values.Quote;

    /// <summary>A Gemma 4-style template: thought channel and tool-call markup as the real template writes them (in a comment).</summary>
    private const string Gemma4Template =
        "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}" +
        "{% if add_generation_prompt %}<|turn>model\n\u0001{% endif %}{# '<|channel>thought\\n' '<|tool_call>call:' + name + '{' '}<tool_call|>' #}";

    private const string WeatherTool = """{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}""";

    [Theory]
    [InlineData("{city:<|\"|>Paris<|\"|>}", """{"city":"Paris"}""")]
    [InlineData("{days:3,city:<|\"|>New York, NY<|\"|>}", """{"days":3,"city":"New York, NY"}""")]
    [InlineData("{a:-1.5e3,b:true,c:false,d:null}", """{"a":-1.5e3,"b":true,"c":false,"d":null}""")]
    [InlineData("{items:[<|\"|>x<|\"|>,{n:1},[]],empty:{}}", """{"items":["x",{"n":1},[]],"empty":{}}""")]
    [InlineData("{<|\"|>odd key<|\"|>:1,\"q\":2,'s':3}", """{"odd key":1,"q":2,"s":3}""")]
    [InlineData("{ text : <|\"|>say \"hi\"\n{not: a dict}<|\"|> , n : 2 }", """{"text":"say \"hi\"\n{not: a dict}","n":2}""")]
    [InlineData("{json:\"a\\\"b\"}", """{"json":"a\"b"}""")]
    [InlineData("{unit:celsius}", """{"unit":"celsius"}""")]
    public void Values_ConvertToJson(string gemma, string json)
    {
        Assert.Equal(json, Gemma4Values.ToJson(gemma));
    }

    [Theory]
    [InlineData("{city:<|\"|>Paris}")]
    [InlineData("{city:<|\"|>Paris<|\"|>")]
    [InlineData("{city}")]
    [InlineData("{a:1}}")]
    [InlineData("")]
    public void Values_RejectMalformedText(string gemma)
    {
        Assert.False(Gemma4Values.TryToJson(gemma, out _));
    }

    [Fact]
    public void Values_RoundTripTheTemplatesNotation()
    {
        const string json = """{"zeta":[1,"two",{"B":null,"a":false}],"Alpha":"x y","beta":{"k":0.5}}""";
        using var doc = JsonDocument.Parse(json);
        string gemma = Gemma4Values.FromJson(doc.RootElement);
        // Keys sorted case-insensitively, bare; strings delimited (the template's format_argument with escape_keys=False).
        Assert.Equal("{Alpha:<|\"|>x y<|\"|>,beta:{k:0.5},zeta:[1,<|\"|>two<|\"|>,{a:false,B:null}]}", gemma);
        using var back = JsonDocument.Parse(Gemma4Values.ToJson(gemma));
        Assert.True(JsonElement.DeepEquals(doc.RootElement, back.RootElement));
    }

    [Fact]
    public void ParseCall_ReadsNameAndArguments()
    {
        Assert.True(Gemma4Values.TryParseCall($"call:get_weather{{city:{Q}Paris{Q}}}", out var call));
        Assert.Equal(new ParsedCall("get_weather", """{"city":"Paris"}"""), call);
        Assert.True(Gemma4Values.TryParseCall("call:ping{}", out call));
        Assert.Equal(new ParsedCall("ping", "{}"), call);
        Assert.False(Gemma4Values.TryParseCall("get_weather{}", out _));
        Assert.False(Gemma4Values.TryParseCall("call:x[1]", out _));
    }

    [Fact]
    public void Template_SelectsTheGemma4Format()
    {
        Assert.Equal([ToolCallFormats.Gemma4], ToolCallFormats.ForTemplate(Gemma4Template));
        Assert.Equal([ToolCallFormats.Hermes], ToolCallFormats.ForTemplate("{{ '<tool_call>' }}"));
        Assert.True(ReasoningMarkers.ForTemplate(Gemma4Template).EndsAtToolCall);
        Assert.False(ReasoningMarkers.Think.EndsAtToolCall);
    }

    private static (string Reasoning, string Content, List<ToolCall> Calls) Parse(string output, bool tools = true)
    {
        var markers = ReasoningMarkers.Gemma4Channel;
        var parser = new ChatOutputParser(new ChatOutputParserOptions
        {
            ToolCallFormats = [ToolCallFormats.Gemma4], ToolNames = tools ? ["get_weather"] : [],
            ReasoningStart = markers.Start, ReasoningEnd = markers.End, ToolCallsEndReasoning = markers.EndsAtToolCall,
        });
        var pieces = new List<ChatOutputPiece>();
        foreach (char c in output)
        {
            pieces.AddRange(parser.Push(c.ToString()));
        }

        pieces.AddRange(parser.Complete());
        string Text(ChatOutputPieceKind kind) => string.Concat(pieces.Where(p => p.Kind == kind).Select(p => p.Text));
        return (Text(ChatOutputPieceKind.Reasoning), Text(ChatOutputPieceKind.Content),
            [.. pieces.Where(p => p.Kind == ChatOutputPieceKind.ToolCall).Select(p => p.Call!)]);
    }

    [Fact]
    public void Parser_ExtractsCallsAfterContent()
    {
        var (reasoning, content, calls) = Parse(
            $"Let me check.<|tool_call>call:get_weather{{city:{Q}Paris{Q},days:3}}<tool_call|><|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>");
        Assert.Equal("", reasoning);
        Assert.Equal("Let me check.", content);
        Assert.Equal(2, calls.Count);
        Assert.All(calls, c => Assert.Equal("get_weather", c.Name));
        Assert.Equal("""{"city":"Paris","days":3}""", calls[0].ArgumentsJson);
        Assert.Equal("""{"city":"Rome"}""", calls[1].ArgumentsJson);
    }

    [Fact]
    public void Parser_CallInsideTheThoughtChannel_EndsTheReasoning()
    {
        var (reasoning, content, calls) = Parse($"<|channel>thought\nThe user wants the weather.<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>");
        Assert.Equal("The user wants the weather.", reasoning);
        Assert.Equal("", content);
        Assert.Equal("""{"city":"Rome"}""", Assert.Single(calls).ArgumentsJson);

        // A closed channel followed by a call works as before.
        (reasoning, content, calls) = Parse($"<|channel>thought\nHmm.<channel|><|tool_call>call:get_weather{{city:{Q}Oslo{Q}}}<tool_call|>");
        Assert.Equal(("Hmm.", ""), (reasoning, content));
        Assert.Equal("""{"city":"Oslo"}""", Assert.Single(calls).ArgumentsJson);
    }

    [Fact]
    public void Parser_WithoutTools_TheMarkersStayText()
    {
        string call = $"<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>";
        var (reasoning, content, calls) = Parse("<|channel>thought\nThinking." + call + "<channel|>Done.", tools: false);
        Assert.Equal("Thinking." + call, reasoning);
        Assert.Equal("Done.", content);
        Assert.Empty(calls);
    }

    [Fact]
    public void Parser_UnknownToolIsACall_BadBlockIsContent()
    {
        // #2563: a call to a tool the request does not offer is still a call (the caller answers it as unknown), not markup in the answer.
        var (_, content, calls) = Parse($"<|tool_call>call:write_file{{content:{Q}Hello world{Q},path:{Q}test_file.txt{Q}}}<tool_call|>");
        Assert.Equal("", content);
        var call = Assert.Single(calls);
        Assert.Equal("write_file", call.Name);
        Assert.Equal("""{"content":"Hello world","path":"test_file.txt"}""", call.ArgumentsJson);
        string bad = "<|tool_call>call:get_weather{city:<tool_call|>";
        Assert.Equal(("", bad, 0), Count(Parse(bad)));

        static (string, string, int) Count((string R, string C, List<ToolCall> Calls) r) => (r.R, r.C, r.Calls.Count);
    }

    private static async Task<ApiHost> Host(bool fallbackBias = false)
    {
        var h = await ApiHost.Create(template: Gemma4Template, mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 300 });
        if (fallbackBias)
        {
            // Masked script tokens fall back to the lowest-cost allowed token: letters and digits before blanks and punctuation.
            var bias = new float[new FakeTokenizer().VocabSize];
            for (int t = 0; t < bias.Length; t++)
            {
                bias[t] = t switch
                {
                    >= 'a' and <= 'z' or >= '0' and <= '9' => 3,
                    '}' => 2,
                    FakeTokenizer.Eos => 1,
                    ' ' or '\t' or '\n' or '\r' => -3,
                    _ => -1,
                };
            }

            h.Decoder.Bias = bias;
        }

        return h;
    }

    private static string Chat(string extra) => $$"""{"model":"fake-model","messages":[{"role":"user","content":"Weather in Rome?"}],"max_tokens":300,"temperature":0{{extra}}}""";

    [Fact]
    public async Task Api_ReturnsToolCallsAndReasoning()
    {
        await using var h = await Host();
        h.Decoder.Script($"<|channel>thought\nI need the weather tool.<|tool_call>call:get_weather{{city:{Q}Rome{Q},days:2}}<tool_call|>");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{WeatherTool}}]"""));
        Assert.Equal(HttpStatusCode.OK, status);
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var msg = choice.GetProperty("message");
        Assert.Equal("I need the weather tool.", msg.GetProperty("reasoning_content").GetString());
        var fn = msg.GetProperty("tool_calls")[0].GetProperty("function");
        Assert.Equal("get_weather", fn.GetProperty("name").GetString());
        Assert.Equal("""{"city":"Rome","days":2}""", fn.GetProperty("arguments").GetString());
    }

    [Theory]
    [InlineData("")]
    [InlineData("<|channel>thought\nCall it.<channel|>")]
    public async Task RequiredToolChoice_ConstrainsTheArguments(string before)
    {
        await using var h = await Host(fallbackBias: true);
        // The script's keys are upper-case and its day count is text: the mask turns them into the schema's.
        h.Decoder.Script(before + $"<|tool_call>call:get_weather{{CITY:{Q}Rome{Q},DAYS:x}}<tool_call|>");
        var (status, body) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{WeatherTool}}],"tool_choice":"required" """));
        Assert.Equal(HttpStatusCode.OK, status);
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var fn = choice.GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function");
        using var args = JsonDocument.Parse(fn.GetProperty("arguments").GetString()!);
        Assert.Equal("Rome", args.RootElement.GetProperty("city").GetString());
        Assert.Equal(JsonValueKind.Number, args.RootElement.GetProperty("days").ValueKind);
    }

    private static bool Accepts(Grammar g, string text, bool whole = true)
    {
        var rt = new GrammarRuntime(g);
        var state = rt.Advance(rt.Initial, Encoding.UTF8.GetBytes(text));
        return state != rt.Dead && (!whole || state.Accepting);
    }

    private static readonly ToolSpec Weather = new("get_weather", null,
        """{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["city"]}""");

    [Fact]
    public async Task RequiredToolChoice_Grammar()
    {
        await using var h = await Host();
        var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Tools = [Weather], ToolChoice = ToolChoice.Required };
        var g = ((GrammarConstraint)h.Model.BuildConstraint(request, h.Model.BuildPrompt(request))!).Grammar;
        string call = $"<|tool_call>call:get_weather{{city:{Q}Rome{Q},days:3,unit:{Q}celsius{Q}}}<tool_call|>";
        Assert.True(Accepts(g, call));
        Assert.True(Accepts(g, call + $"<|tool_call>call:get_weather{{city:{Q}Oslo{Q}}}<tool_call|>"));
        Assert.True(Accepts(g, "<|channel>thought\nThe weather tool.<channel|>" + call));
        // A call may also end the open thought channel, but a closed channel must be followed by a call, not text (#703).
        Assert.True(Accepts(g, "<|channel>thought\nThe weather tool." + call));
        Assert.False(Accepts(g, "<|channel>thought\nA joke.<channel|>Why", whole: false));
        Assert.False(Accepts(g, "Why", whole: false));
        // Members in the template's order, required ones present, typed values and enums.
        Assert.False(Accepts(g, $"<|tool_call>call:get_weather{{days:3,city:{Q}Rome{Q}}}", whole: false));
        Assert.False(Accepts(g, "<|tool_call>call:get_weather{days:3}<tool_call|>"));
        Assert.False(Accepts(g, $"<|tool_call>call:get_weather{{city:{Q}Rome{Q},days:{Q}3", whole: false));
        Assert.False(Accepts(g, $"<|tool_call>call:get_weather{{city:{Q}Rome{Q},unit:{Q}kelvin", whole: false));
        Assert.False(Accepts(g, "<|tool_call>call:send_mail", whole: false));
        Assert.False(Accepts(g, "<|channel>thought\nhm", whole: true));
    }

    [Fact]
    public async Task RequiredToolChoice_Grammar_PromptInsideTheChannel()
    {
        await using var h = await Host();
        var request = new ChatRequest { Messages = [new ChatTurn("user", "hi")], Tools = [Weather], ToolChoice = ToolChoice.Required };
        var prompt = h.Model.BuildPrompt(request) with { StartsInReasoning = true };
        var g = ((GrammarConstraint)h.Model.BuildConstraint(request, prompt)!).Grammar;
        string call = $"<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>";
        Assert.True(Accepts(g, "The tool said 14.<channel|>" + call));
        Assert.True(Accepts(g, "The tool said 14." + call));
        Assert.False(Accepts(g, "The tool said 14.<channel|>It", whole: false));
    }

    [Fact]
    public void ArgumentGrammar_FollowsTheSchema()
    {
        const string schema = """
            {"type":"object","properties":{
              "Zeta":{"type":"array","items":{"type":"number"}},
              "alpha":{"type":"object","properties":{"b":{"type":"boolean"},"A":{"type":["string","null"]}},"required":["A"]},
              "my key":{"$ref":"#/$defs/k"},
              "any":{}},
             "required":["Zeta"],"$defs":{"k":{"const":{"x":"y"}}}}
            """;
        var builder = new GrammarBuilder();
        builder.Add("root", new Gemma4ArgumentGrammar(builder).Arguments(schema));
        var g = builder.Build("root");
        Assert.True(Accepts(g, "{Zeta:[]}"));
        Assert.True(Accepts(g, $"{{alpha:{{A:null,b:true}},any:[{Q}x{Q},{{q:1}}],{Q}my key{Q}:{{x:{Q}y{Q}}},Zeta:[1.5,-2]}}"));
        Assert.True(Accepts(g, $"{{alpha:{{A:{Q}s{Q}}}, Zeta:[1]}}"));
        Assert.False(Accepts(g, "{alpha:{A:null}}"));
        Assert.False(Accepts(g, "{Zeta:[1],alpha:{A:null}}"));
        Assert.False(Accepts(g, "{alpha:{b:true},Zeta:[1]}"));
        Assert.False(Accepts(g, $"{{Zeta:[{Q}1{Q}]}}"));
        Assert.False(Accepts(g, $"{{{Q}my key{Q}:{{x:{Q}z{Q}}},Zeta:[]}}"));
        Assert.False(Accepts(g, "{Zeta:[],extra:1}"));
    }

    [Fact]
    public async Task RequiredToolChoice_CallMayEndAnOpenThoughtChannel()
    {
        // Inside the open channel the mask also allows reasoning text, so only a valid call ends it; the output may then end.
        await using var h = await Host(fallbackBias: true);
        h.Decoder.Script($"<|channel>thought\nCall it.<|tool_call>call:get_weather{{city:{Q}Rome{Q},days:4}}<tool_call|>");
        var (_, body) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{WeatherTool}}],"tool_choice":"required" """));
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        Assert.Equal("Call it.", choice.GetProperty("message").GetProperty("reasoning_content").GetString());
        var fn = choice.GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function");
        Assert.Equal("""{"city":"Rome","days":4}""", fn.GetProperty("arguments").GetString());
    }

    [Fact]
    public async Task StrictTool_TextAnswerStaysFree_CallIsConstrained()
    {
        await using var h = await Host(fallbackBias: true);
        string strictTool = WeatherTool.Replace("\"name\":\"get_weather\",", "\"name\":\"get_weather\",\"strict\":true,");
        h.Decoder.Script("No call needed.");
        var (_, free) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{strictTool}}]"""));
        Assert.Equal("No call needed.", free.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());

        h.Decoder.Script($"<|tool_call>call:get_weather{{CITY:{Q}Rome{Q}}}<tool_call|>");
        var (_, called) = await h.PostJson("/v1/chat/completions", Chat($$""","tools":[{{strictTool}}]"""));
        var fn = called.GetProperty("choices")[0].GetProperty("message").GetProperty("tool_calls")[0].GetProperty("function");
        Assert.Equal("""{"city":"Rome"}""", fn.GetProperty("arguments").GetString());
    }
}
