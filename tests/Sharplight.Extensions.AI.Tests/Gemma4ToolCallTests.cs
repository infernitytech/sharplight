using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm.Serving.Chat;
using ChatFinishReason = Microsoft.Extensions.AI.ChatFinishReason;
using ChatMessage = Microsoft.Extensions.AI.ChatMessage;

namespace Sharplight.Extensions.AI.Tests;

/// <summary>
/// <see cref="SharplightChatClient"/> with a Gemma 4 chat template (#733): <c>&lt;|tool_call&gt;call:NAME{...}&lt;tool_call|&gt;</c> becomes a
/// <see cref="FunctionCallContent"/> (also when the call starts inside the open thought channel), and tool calls in the history reach the
/// template with their arguments as a mapping.
/// </summary>
public class Gemma4ToolCallTests
{
    private const string Q = Gemma4Values.Quote;

    /// <summary>A Gemma 4-style template: renders history calls the way the real one does (needs a mapping), and names the markers ForTemplate detects.</summary>
    private const string Gemma4Template =
        "{%- for m in messages %}<|turn>{{ m.role }}\n" +
        "{%- if m.tool_calls %}{% for tc in m.tool_calls %}<|tool_call>call:{{ tc.function.name }}" +
        "{% if tc.function.arguments is mapping %}{{ '{' }}{% for k, v in tc.function.arguments | dictsort %}{{ k }}:" +
        "{% if v is string %}<|\"|>{{ v }}<|\"|>{% else %}{{ v }}{% endif %}{% if not loop.last %},{% endif %}{% endfor %}{{ '}' }}" +
        "{% else %}[not a mapping]{% endif %}<tool_call|>{% endfor %}{% endif %}" +
        "{%- if m.content %}{{ m.content }}{% endif %}<turn|>\n{% endfor %}" +
        "{%- if add_generation_prompt %}<|turn>model\n{% if enable_thinking %}<|channel>thought\n{% endif %}{% endif %}" +
        "{# '<|channel>thought\\n' '<|tool_call>call:' #}";

    private static readonly AIFunction Weather = AIFunctionFactory.Create((string city, int days, string zip) => "x", "get_weather");

    private static async Task<(List<AIContent> All, ChatFinishReason? Finish, FakeBackend Backend)> RunAsync(IEnumerable<ChatMessage> messages,
        ChatOptions? options, SharplightChatClientOptions? clientOptions, params string[] pieces)
    {
        var backend = new FakeBackend(pieces) { TemplateSource = Gemma4Template };
        using var client = new SharplightChatClient(backend, clientOptions, ownsModel: true);
        var all = new List<AIContent>();
        ChatFinishReason? finish = null;
        await foreach (var update in client.GetStreamingResponseAsync(messages, options, TestContext.Current.CancellationToken))
        {
            all.AddRange(update.Contents.Where(content => content is not UsageContent));
            finish = update.FinishReason ?? finish;
        }

        return (all, finish, backend);
    }

    private static Task<(List<AIContent> All, ChatFinishReason? Finish, FakeBackend Backend)> RunAsync(ChatOptions? options, params string[] pieces)
        => RunAsync([new ChatMessage(ChatRole.User, "Weather in Rome?")], options, null, pieces);

    private static string Text(IEnumerable<AIContent> contents) => string.Concat(contents.OfType<TextContent>().Select(t => t.Text));

    private static string Reasoning(IEnumerable<AIContent> contents) => string.Concat(contents.OfType<TextReasoningContent>().Select(t => t.Text));

    [Fact]
    public async Task CallsAreParsedAndCoercedToTheSchema()
    {
        var (all, finish, _) = await RunAsync(new ChatOptions { Tools = [Weather] },
            "Let me check.<|tool_", $"call>call:get_weather{{city:{Q}Rome{Q},days:2,zip:10001}}<tool_call|>",
            $"<|tool_call>call:get_weather{{city:{Q}Oslo{Q}}}<tool_call|>");
        Assert.Equal("Let me check.", Text(all));
        var calls = all.OfType<FunctionCallContent>().ToList();
        Assert.Equal(2, calls.Count);
        Assert.All(calls, c => Assert.Equal("get_weather", c.Name));
        Assert.Equal("Rome", calls[0].Arguments!["city"]);
        Assert.Equal(2, ((JsonElement)calls[0].Arguments!["days"]!).GetInt32());
        Assert.Equal("10001", calls[0].Arguments!["zip"]); // declared string: the bare number stays text
        Assert.Equal("Oslo", calls[1].Arguments!["city"]);
        Assert.NotEqual(calls[0].CallId, calls[1].CallId);
        Assert.Equal(ChatFinishReason.ToolCalls, finish);
    }

    [Fact]
    public async Task CallInsideTheThoughtChannelEndsTheReasoning()
    {
        var (all, finish, _) = await RunAsync(new ChatOptions { Tools = [Weather] },
            "<|channel>thought\nThe user wants the weather.", $"<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>");
        Assert.Equal("The user wants the weather.", Reasoning(all));
        Assert.Equal("", Text(all));
        Assert.Equal("Rome", Assert.Single(all.OfType<FunctionCallContent>()).Arguments!["city"]);
        Assert.Equal(ChatFinishReason.ToolCalls, finish);
    }

    [Fact]
    public async Task WithoutToolsTheMarkersStayText()
    {
        string call = $"<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>";
        var (all, _, _) = await RunAsync(null, call);
        Assert.Empty(all.OfType<FunctionCallContent>());
        Assert.Equal(call, Text(all));
    }

    [Fact]
    public async Task UnknownToolIsACallBadBlockStaysText()
    {
        // #2563: a call to a tool the request does not offer comes back as a call (a function-invoking client answers it as not found), not as text.
        string unknown = $"<|tool_call>call:send_mail{{to:{Q}x{Q}}}<tool_call|>";
        var (all, _, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, unknown);
        var call = Assert.Single(all.OfType<FunctionCallContent>());
        Assert.Equal("send_mail", call.Name);
        Assert.Equal("x", call.Arguments!["to"]);
        Assert.Equal("", Text(all));

        string bad = "<|tool_call>call:get_weather{city:<tool_call|>";
        (all, _, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, bad);
        Assert.Empty(all.OfType<FunctionCallContent>());
        Assert.Equal(bad, Text(all));
    }

    [Fact]
    public async Task CustomParserMarkersAreUsed()
    {
        // Parsers set by the caller win over template detection: the first parser's markers delimit the blocks, so Gemma 4 calls stay
        // text (the Gemma 4 parser further down the list has other markers and is not used) and the caller's own format is parsed.
        var options = new SharplightChatClientOptions { ToolCallParsers = [new CallTagParser(), new Gemma4ToolCallParser()] };
        string gemma = $"<|tool_call>call:get_weather{{city:{Q}Rome{Q}}}<tool_call|>";
        var (all, _, _) = await RunAsync([new ChatMessage(ChatRole.User, "q")], new ChatOptions { Tools = [Weather] }, options,
            gemma, "<call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Oslo\"}}</call>");
        Assert.Equal(gemma, Text(all));
        Assert.Equal("get_weather", Assert.Single(all.OfType<FunctionCallContent>()).Name);
    }

    [Fact]
    public async Task HistoryCallsReachTheTemplateAsMappings()
    {
        var args = JsonSerializer.Deserialize<Dictionary<string, object?>>("""{"city":"Rome","days":2}""");
        ChatMessage[] history =
        [
            new(ChatRole.User, "Weather in Rome?"),
            new(ChatRole.Assistant, [new FunctionCallContent("c1", "get_weather", args)]),
            new(ChatRole.Tool, [new FunctionResultContent("c1", "sunny")]),
        ];
        var (all, _, backend) = await RunAsync(history, new ChatOptions { Tools = [Weather] }, null, "It is sunny.");
        Assert.Equal("It is sunny.", Text(all));
        Assert.Contains($"<|tool_call>call:get_weather{{city:{Q}Rome{Q},days:2}}<tool_call|>", backend.Last!.Prompt, StringComparison.Ordinal);
    }

    [Fact]
    public void Parser_ReadsGemma4Blocks()
    {
        var parser = new Gemma4ToolCallParser();
        var tools = new ToolSchemas([Weather]);
        var call = parser.TryParse($"call:get_weather{{city:{Q}New York, NY{Q},days:3}}", tools);
        Assert.NotNull(call);
        Assert.Equal("New York, NY", call.Arguments!["city"]);
        Assert.Equal(3, ((JsonElement)call.Arguments["days"]!).GetInt32());
        Assert.Null(parser.TryParse("{\"name\":\"get_weather\"}", tools));
        Assert.Null(parser.TryParse("call:get_weather{city:", tools));
    }
}
