using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;

namespace Sharplight.Serving.Tests;

/// <summary>The chat controls of #1082: one reasoning option, one tool choice, the response format with its prompt hint, shared request members.</summary>
public class ChatRequestOptionsTests
{
    private static readonly IReadOnlyList<ChatTurn> Messages = [new("user", "hi")];

    [Fact]
    public void Factories_NormalizeTheirValues()
    {
        Assert.Same(ChatReasoning.Off, ChatReasoning.WithEffort("none"));
        Assert.Equal((true, "high"), (ChatReasoning.WithEffort("high").Enabled, ChatReasoning.WithEffort("high").Effort));
        Assert.Equal((true, (string?)null), (ChatReasoning.On.Enabled, ChatReasoning.On.Effort));
        Assert.Equal((false, "none"), (ChatReasoning.Off.Enabled, ChatReasoning.Off.Effort));
        Assert.Equal((ToolChoiceMode.Function, "f"), (ToolChoice.Function("f").Mode, ToolChoice.Function("f").FunctionName));
        Assert.Equal(ToolChoice.Function("f"), ToolChoice.Function("f"));
        Assert.Throws<ArgumentException>(() => ToolChoice.Function(""));
        Assert.Same(ToolChoice.Auto, new ChatRequest { Messages = Messages }.ToolChoice);
        Assert.Same(OutputFormat.JsonObject, OutputFormat.JsonObject.WithPromptHint(null));
        Assert.False(OutputFormat.JsonObject.WithPromptHint(false).AddsPromptHint);
    }

    [Fact]
    public void SharedMembers_HaveTheSameDefaultsOnEveryRequest()
    {
        GenerationRequestBase[] requests = [new GenerationRequest { PromptTokens = new[] { 1 } }, new ChatRequest { Messages = Messages }, new CompletionRequest()];
        foreach (var r in requests)
        {
            Assert.True(r.StopAtEog);
            Assert.True(r.SkipSpecialTokens);
            Assert.Null(r.QueueTimeout);
            Assert.Equal(new Sharplight.Llm.SamplingOptions(), r.Sampling);
        }
    }

    [Fact]
    public async Task Reasoning_SetsTheTemplatesEnableThinking_AndWinsOverTheContext()
    {
        await using var h = await ApiHost.Create();
        string plain = h.Model.BuildPrompt(new ChatRequest { Messages = Messages }).Text;
        string off = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Reasoning = ChatReasoning.Off }).Text;
        string offByEffort = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Reasoning = ChatReasoning.WithEffort("none") }).Text;
        string onOverContext = h.Model.BuildPrompt(new ChatRequest
        {
            Messages = Messages, Reasoning = ChatReasoning.On, TemplateContext = new Dictionary<string, object?> { ["enable_thinking"] = false },
        }).Text;
        string offByContext = h.Model.BuildPrompt(new ChatRequest
        {
            Messages = Messages, TemplateContext = new Dictionary<string, object?> { ["enable_thinking"] = false },
        }).Text;

        Assert.Contains("<think>\n\n</think>", off, StringComparison.Ordinal);
        Assert.DoesNotContain("<think>", plain, StringComparison.Ordinal);
        Assert.Equal(off, offByEffort);
        Assert.Equal(plain, onOverContext);
        Assert.Equal(off, offByContext);
    }

    [Theory]
    [InlineData("low", "Reasoning effort is set to low.")]
    [InlineData("xhigh", "Reasoning effort is set to xhigh.")]
    [InlineData("none", "Reasoning effort is set to off.")]
    [InlineData(null, "Reasoning effort is set to high.")]
    public async Task ReasoningEffort_ReachesTheTemplatesReasoningEffort(string? effort, string expected)
    {
        await using var h = await ApiHost.Create(template: TemplateFile("Qwen4-35B-A3B.jinja"));
        var reasoning = effort is null ? ChatReasoning.On : ChatReasoning.WithEffort(effort);
        string text = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Reasoning = reasoning }).Text;
        Assert.Contains(expected, text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ReasoningEffort_FromTheTemplateContextWins()
    {
        await using var h = await ApiHost.Create(template: TemplateFile("Qwen4-35B-A3B.jinja"));
        string text = h.Model.BuildPrompt(new ChatRequest
        {
            Messages = Messages, Reasoning = ChatReasoning.WithEffort("xhigh"), TemplateContext = new Dictionary<string, object?> { ["reasoning_effort"] = "low" },
        }).Text;
        Assert.Contains("Reasoning effort is set to low.", text, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("Qwen4-35B-A3B.jinja", "medium")]
    [InlineData("Qwen3.8-27B.jinja", "high")]
    public async Task ReasoningEffort_TheTemplateRejects_RendersTheTemplatesDefault(string template, string effort)
    {
        await using var h = await ApiHost.Create(template: TemplateFile(template));
        string rejected = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Reasoning = ChatReasoning.WithEffort(effort) }).Text;
        string on = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Reasoning = ChatReasoning.On }).Text;
        Assert.Equal(on, rejected);
    }

    private static string TemplateFile(string name) => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Templates", name));

    [Fact]
    public async Task ToolChoiceFunction_OffersOnlyThatTool()
    {
        await using var h = await ApiHost.Create();
        var weather = new ToolSpec("weather", "Weather of a city", """{"type":"object","properties":{"city":{"type":"string"}}}""");
        var time = new ToolSpec("time", "Time of a city", """{"type":"object","properties":{"city":{"type":"string"}}}""");
        string auto = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Tools = [weather, time] }).Text;
        string one = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Tools = [weather, time], ToolChoice = ToolChoice.Function("time") }).Text;
        string none = h.Model.BuildPrompt(new ChatRequest { Messages = Messages, Tools = [weather, time], ToolChoice = ToolChoice.None }).Text;

        Assert.Contains("Weather of a city", auto, StringComparison.Ordinal);
        Assert.Contains("Time of a city", one, StringComparison.Ordinal);
        Assert.DoesNotContain("Weather of a city", one, StringComparison.Ordinal);
        Assert.DoesNotContain("Time of a city", none, StringComparison.Ordinal);
    }
}
