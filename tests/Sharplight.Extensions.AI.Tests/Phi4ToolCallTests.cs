using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.Llm;
using Sharplight.Tokenizers;
using ChatFinishReason = Microsoft.Extensions.AI.ChatFinishReason;
using ChatMessage = Microsoft.Extensions.AI.ChatMessage;

namespace Sharplight.Extensions.AI.Tests;

/// <summary>
/// <see cref="SharplightChatClient"/> with a Phi-4-mini chat template (#2812): <c>&lt;|tool_call|&gt;[{"name":..,"arguments":{..}}, ...]&lt;|/tool_call|&gt;</c>
/// becomes one <see cref="FunctionCallContent"/> per list entry, and the markers stay visible although the template never writes them.
/// </summary>
public class Phi4ToolCallTests
{
    /// <summary>Phi-4-mini's template (as in ChatTemplateTests): tools declared in <c>&lt;|tool|&gt;..&lt;|/tool|&gt;</c> of the system turn.</summary>
    private const string Phi4MiniTemplate =
        "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}"
        + "{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}"
        + "{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}"
        + "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}";

    private static readonly AIFunction Weather = AIFunctionFactory.Create((string city, int days) => "x", "get_weather");

    private static async Task<(List<AIContent> All, ChatFinishReason? Finish, FakeBackend Backend)> RunAsync(ChatOptions? options,
        SharplightChatClientOptions? clientOptions, params string[] pieces)
    {
        var backend = new FakeBackend(pieces) { TemplateSource = Phi4MiniTemplate };
        using var client = new SharplightChatClient(backend, clientOptions, ownsModel: true);
        var all = new List<AIContent>();
        ChatFinishReason? finish = null;
        await foreach (var update in client.GetStreamingResponseAsync([new ChatMessage(ChatRole.User, "Weather in Rome?")], options,
            TestContext.Current.CancellationToken))
        {
            all.AddRange(update.Contents.Where(content => content is not UsageContent));
            finish = update.FinishReason ?? finish;
        }

        return (all, finish, backend);
    }

    private static string Text(IEnumerable<AIContent> contents) => string.Concat(contents.OfType<TextContent>().Select(t => t.Text));

    [Fact]
    public async Task OneBlockWithAListBecomesSeveralCalls()
    {
        var (all, finish, backend) = await RunAsync(new ChatOptions { Tools = [Weather] }, null,
            "<|tool_", "call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\", \"days\": 2}}, ",
            "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}]<|/tool_call|>");
        Assert.Equal("", Text(all));
        var calls = all.OfType<FunctionCallContent>().ToList();
        Assert.Equal(2, calls.Count);
        Assert.All(calls, c => Assert.Equal("get_weather", c.Name));
        Assert.Equal("Rome", calls[0].Arguments!["city"]);
        Assert.Equal(2, ((JsonElement)calls[0].Arguments!["days"]!).GetInt32());
        Assert.Equal("Oslo", calls[1].Arguments!["city"]);
        Assert.NotEqual(calls[0].CallId, calls[1].CallId);
        Assert.Equal(ChatFinishReason.ToolCalls, finish);
        Assert.Contains("<|tool|>[{\"name\": \"get_weather\"", backend.Last!.Prompt, StringComparison.Ordinal); // the tools reach the system turn
    }

    [Fact]
    public async Task TextBeforeASingleCallStaysText()
    {
        var (all, finish, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, null,
            "Let me check. <|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}]<|/tool_call|>");
        Assert.Equal("Let me check.", Text(all));
        Assert.Equal("Rome", Assert.Single(all.OfType<FunctionCallContent>()).Arguments!["city"]);
        Assert.Equal(ChatFinishReason.ToolCalls, finish);
    }

    [Fact]
    public async Task BadBlockAndHermesMarkersStayText()
    {
        string bad = "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": <|/tool_call|>";
        var (all, _, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, null, bad);
        Assert.Empty(all.OfType<FunctionCallContent>());
        Assert.Equal(bad, Text(all));

        string hermes = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}</tool_call>";
        (all, _, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, null, hermes);
        Assert.Empty(all.OfType<FunctionCallContent>());
        Assert.Equal(hermes, Text(all));
    }

    [Fact]
    public async Task CustomParsersTurnTheDetectionOff()
    {
        var options = new SharplightChatClientOptions { ToolCallParsers = [new CallTagParser()] };
        string phi = "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}]<|/tool_call|>";
        var (all, _, _) = await RunAsync(new ChatOptions { Tools = [Weather] }, options, phi);
        Assert.Empty(all.OfType<FunctionCallContent>());
        Assert.Equal(phi, Text(all));
    }

    [Fact]
    public void Parser_ReadsListsAndSingleObjects()
    {
        var parser = new Phi4ToolCallParser();
        var tools = new ToolSchemas([Weather]);
        var calls = parser.TryParseAll("[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}, {\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Oslo\\\"}\"}]", tools);
        Assert.NotNull(calls);
        Assert.Equal(["Rome", "Oslo"], calls.Select(c => ((JsonElement)c.Arguments!["city"]!).GetString()));
        Assert.Null(parser.TryParse("[{\"name\": \"a\", \"arguments\": {}}, {\"name\": \"b\", \"arguments\": {}}]", tools)); // several: TryParseAll only
        Assert.Equal("get_weather", parser.TryParse("{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}", tools)?.Name);
        Assert.Null(parser.TryParseAll("[{\"name\": \"get_weather\", \"arguments\": \"Rome\"}]", tools)); // arguments are no object
        Assert.Null(parser.TryParseAll("call:get_weather{city:Rome}", tools));
        Assert.Null(parser.TryParseAll("", tools));
    }

    [Fact]
    public void DefaultTryParseAllWrapsTryParse()
    {
        IToolCallParser parser = new CallTagParser();
        var tools = new ToolSchemas([Weather]);
        Assert.Equal("get_weather", Assert.Single(parser.TryParseAll("{\"name\": \"get_weather\", \"arguments\": {}}", tools)!).Name);
        Assert.Null(parser.TryParseAll("not json", tools));
    }

    [Fact]
    public void ToolCallMarkersStayVisibleAlthoughTheTemplateNeverWritesThem()
    {
        string[] tokens = ["<unk>", "<s>", "</s>", "<|tool_call|>", "<|/tool_call|>", "<|assistant|>", "<|secret|>", "▁a"];
        int[] types = [2, 3, 3, 3, 3, 3, 3, 1];
        var tokenizer = TokenizerFactory.Create(new TokenizerData
        {
            Model = "spm", Tokens = tokens, Scores = new float[tokens.Length], TokenTypes = types, BosId = 1, EosId = 2, UnkId = 0,
        });
        var keep = new ChatSpecialTokens(tokenizer, Phi4MiniTemplate).Apply(new TextGenerationOptions()).KeepSpecialTokens;
        Assert.NotNull(keep);
        Assert.Contains(3, keep);
        Assert.Contains(4, keep);
        Assert.Contains(5, keep); // written by the template
        Assert.DoesNotContain(6, keep);
    }
}
