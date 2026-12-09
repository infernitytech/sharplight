using System.Text;
using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Structured;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A reasoning token budget of its own (#2642, <see cref="ChatReasoning.MaxTokens"/>): at the budget the engine writes the reasoning end marker,
/// the answer keeps its own <see cref="ChatRequest.MaxTokens"/>, and finish reason <c>length</c> means the answer limit ended it.
/// </summary>
public sealed class ReasoningBudgetTests
{
    private static readonly IReadOnlyList<ChatTurn> Messages = [new("user", "17 * 3?")];

    /// <summary>A Gemma 4-style template (#693) whose model opens the thought channel itself.</summary>
    private const string Gemma4Template =
        "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}" +
        "{% if add_generation_prompt %}<|turn>model\n\u0001{% endif %}{# '<|channel>thought\\n' + thinking_text + '\\n<channel|>' #}";

    /// <summary>
    /// A thinking model: it opens the block with <paramref name="start"/>, reasons with 'r' until <paramref name="thoughts"/> are written (never,
    /// when null), then writes <paramref name="end"/>; after the end marker (its own or the forced one) it answers with <paramref name="answer"/> 'a'
    /// (forever, when null) and ends.
    /// </summary>
    private static Func<IReadOnlyList<int>, int> Thinker(int[] start, int[] end, int? thoughts, int? answer) => ctx =>
    {
        int m = -1;
        for (int i = ctx.Count - 1; i >= 0; i--)
        {
            if (ctx[i] == FakeBatchDecoder.Marker)
            {
                m = i;
                break;
            }
        }

        var output = ctx.Skip(m + 1).ToList();
        if (output.Count < start.Length)
        {
            return start[output.Count];
        }

        int closed = IndexOf(output, end);
        if (closed < 0)
        {
            int written = output.Count - start.Length;
            return thoughts is int t && written >= t ? end[Math.Max(0, written - t)] : 'r';
        }

        int answered = output.Count - closed - end.Length;
        return answer is int a && answered >= a ? FakeTokenizer.Eos : 'a';
    };

    private static int IndexOf(List<int> seq, int[] part)
    {
        for (int i = 0; i + part.Length <= seq.Count; i++)
        {
            if (seq.Skip(i).Take(part.Length).SequenceEqual(part))
            {
                return i;
            }
        }

        return -1;
    }

    private static readonly int[] Think = [FakeTokenizer.Think];
    private static readonly int[] EndThink = [.. Encoding.ASCII.GetBytes("</think>").Select(b => (int)b)];

    private static async Task<ChatChoice> Run(ApiHost h, ChatReasoning? reasoning, int maxTokens, OutputFormat? format = null)
    {
        var result = await h.Model.Submit(new ChatRequest
        {
            Messages = Messages, Reasoning = reasoning, MaxTokens = maxTokens, Sampling = SamplingOptions.Greedy, ResponseFormat = format,
        }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        return result.Choices[0];
    }

    [Fact]
    public async Task WithoutABudget_ReasoningUsesTheWholeLimit()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: 5);
        var c = await Run(h, ChatReasoning.On, maxTokens: 30);
        Assert.Equal("", c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(30, c.Usage.CompletionTokens);
    }

    [Fact]
    public async Task ReasoningStopsAtTheBudget_TheAnswerGetsItsFullLimit()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(20), maxTokens: 10);
        Assert.Equal(new string('r', 20), c.Reasoning);
        Assert.Equal(new string('a', 10), c.Text);
        // The answer limit ended it: <think> + 20 reasoning tokens + the 8 forced bytes of </think> + 10 answer tokens.
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(1 + 20 + 8 + 10, c.Usage.CompletionTokens);
    }

    [Fact]
    public async Task AnAnswerThatEndsByItself_FinishesWithStop()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: 4);
        var c = await Run(h, ChatReasoning.WithEffort("high").WithMaxTokens(12), maxTokens: 10);
        Assert.Equal(new string('r', 12), c.Reasoning);
        Assert.Equal("aaaa", c.Text);
        Assert.Equal(FinishReason.Stop, c.Finish);
    }

    [Fact]
    public async Task ReasoningThatEndsEarly_IsNotCut_AndTheAnswerKeepsItsOwnLimit()
    {
        // #2668: the unused budget does not go to the answer; the answer limit counts from the end marker.
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: 5, answer: null);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(20), maxTokens: 10);
        Assert.Equal("rrrrr", c.Reasoning);
        Assert.Equal(new string('a', 10), c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(1 + 5 + 8 + 10, c.Usage.CompletionTokens);
    }

    [Fact]
    public async Task ReasoningThatEndsEarly_LeavesItsBudgetToTheAnswer_WhenAsked()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: 5, answer: null);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(20) with { AnswerTakesUnusedBudget = true }, maxTokens: 10);
        Assert.Equal("rrrrr", c.Reasoning);
        Assert.Equal(new string('a', 10 + 15), c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
    }

    [Fact]
    public async Task DefaultReasoning_WithoutReasoning_TheAnswerIsCutAtItsLimit()
    {
        // #2668 (#2643 finding): a thinking-by-default model that answers without a block (Qwen3 with /no_think writes no reasoning or an
        // empty block) got budget + answer limit tokens of answer.
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker([], [], thoughts: null, answer: null);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(20), maxTokens: 10);
        Assert.Equal(new string('a', 10), c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(10, c.Usage.CompletionTokens);
    }

    [Fact]
    public async Task TheDefaultAnswerLimitAppliesWhenNoneIsGiven()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model", DefaultMaxTokens = 6 });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(3), maxTokens: 0);
        Assert.Equal("rrr", c.Reasoning);
        Assert.Equal("aaaaaa", c.Text);
    }

    [Fact]
    public async Task Gemma4ThoughtChannel_IsClosedWithItsControlToken()
    {
        await using var h = await ApiHost.Create(template: Gemma4Template, mo: new ModelServiceOptions { ModelName = "fake-model" });
        int[] start = [FakeTokenizer.ChannelStart, .. Encoding.ASCII.GetBytes("thought\n").Select(b => (int)b)];
        h.Decoder.Next = Thinker(start, [FakeTokenizer.ChannelEnd], thoughts: null, answer: 3);
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(7), maxTokens: 10);
        // The line break after the channel name counts (the parser drops it as leading whitespace), so 6 'r' fill the budget of 7.
        Assert.Equal("rrrrrr", c.Reasoning);
        Assert.Equal("aaa", c.Text);
        Assert.Equal(FinishReason.Stop, c.Finish);
    }

    [Fact]
    public async Task ResponseFormat_WrapsTheBudget_TheAnswerIsStillConstrained()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        var json = Encoding.ASCII.GetBytes("""{"n":51}""").Select(b => (int)b).ToArray();
        var thinker = Thinker(Think, EndThink, thoughts: null, answer: 0);
        h.Decoder.Next = ctx =>
        {
            int next = thinker(ctx);
            if (next != FakeTokenizer.Eos)
            {
                return next;
            }

            // After the end marker: the JSON answer, byte by byte.
            int m = ctx.Count - 1 - ctx.Reverse().ToList().IndexOf(FakeBatchDecoder.Marker);
            var output = ctx.Skip(m + 1).ToList();
            int answered = output.Count - IndexOf(output, EndThink) - EndThink.Length;
            return answered < json.Length ? json[answered] : FakeTokenizer.Eos;
        };
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(9), maxTokens: 20, OutputFormat.JsonObject.WithPromptHint(false));
        Assert.Equal(new string('r', 9), c.Reasoning);
        Assert.Equal("""{"n":51}""", c.Text);
    }

    [Fact]
    public async Task ThinkingOff_IgnoresTheBudget()
    {
        Assert.Same(ChatReasoning.Off, ChatReasoning.Off.WithMaxTokens(5));
        Assert.Null(ChatReasoning.On.WithMaxTokens(5).WithMaxTokens(null).MaxTokens);
        Assert.Equal(ChatReasoning.On.WithMaxTokens(5), ChatReasoning.On.WithMaxTokens(5));
        Assert.NotEqual(ChatReasoning.On, ChatReasoning.On.WithMaxTokens(5));
        Assert.Throws<ArgumentOutOfRangeException>(() => ChatReasoning.On.WithMaxTokens(-1));
        await using var h = await ApiHost.Create(template: ApiHost.Template.Replace("<think>\n\n</think>\n\n", ""), mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Script("plain answer");
        var c = await Run(h, ChatReasoning.On.WithMaxTokens(2), maxTokens: 50);
        Assert.Equal("plain answer", c.Text);
    }

    /// <summary>
    /// A template that does not think unless asked (#2652): without <c>enable_thinking</c> on it closes an empty reasoning block in the prompt,
    /// as Qwen3 does for <c>enable_thinking=false</c> (Gemma 4 instead adds <c>&lt;|think|&gt;</c> only when asked).
    /// </summary>
    private static readonly string ThinksWhenAsked = ApiHost.Template.Replace(
        "{% if enable_thinking is defined and enable_thinking == false %}", "{% if not (enable_thinking is defined and enable_thinking) %}");

    [Fact]
    public async Task DefaultReasoning_OnATemplateThatThinksByDefault_IsCutAtTheBudget()
    {
        Assert.Null(ChatReasoning.Default.WithMaxTokens(20).Enabled);
        Assert.Equal(ChatReasoning.Default, ChatReasoning.Default.WithMaxTokens(20).WithMaxTokens(null));
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        // The model opens <think> itself (Qwen3 with enable_thinking unset), the constraint counts from there.
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var c = await Run(h, ChatReasoning.Default.WithMaxTokens(20), maxTokens: 10);
        Assert.Equal(new string('r', 20), c.Reasoning);
        Assert.Equal(new string('a', 10), c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(1 + 20 + 8 + 10, c.Usage.CompletionTokens);
    }

    [Fact]
    public async Task DefaultReasoning_OnATemplateThatThinksWhenAsked_KeepsThinkingOff_AndTheLimit()
    {
        await using var h = await ApiHost.Create(template: ThinksWhenAsked, mo: new ModelServiceOptions { ModelName = "fake-model" });
        // The prompt closes the reasoning block (enable_thinking stays unset), so the model answers: no marker forced, the limit is the request's.
        h.Decoder.Next = Thinker([], [], thoughts: null, answer: null);
        var c = await Run(h, ChatReasoning.Default.WithMaxTokens(3), maxTokens: 10);
        Assert.Null(c.Reasoning);
        Assert.Equal(new string('a', 10), c.Text);
        Assert.Equal(FinishReason.Length, c.Finish);
        Assert.Equal(10, c.Usage.CompletionTokens);

        // Thinking on explicitly still applies the budget on the same template.
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        c = await Run(h, ChatReasoning.On.WithMaxTokens(3), maxTokens: 10);
        Assert.Equal("rrr", c.Reasoning);
        Assert.Equal(new string('a', 10), c.Text);
    }

    [Fact]
    public async Task OpenAiChat_BudgetAlone_KeepsTheTemplateDefault()
    {
        await using var h = await ApiHost.Create(template: ThinksWhenAsked, mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker([], [], thoughts: null, answer: null);
        var (_, body) = await h.PostJson("/v1/chat/completions",
            """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"max_tokens":10,"reasoning":{"max_tokens":3}}""");
        var choice = body.GetProperty("choices")[0];
        Assert.Equal(new string('a', 10), choice.GetProperty("message").GetProperty("content").GetString());
        Assert.Equal(10, body.GetProperty("usage").GetProperty("completion_tokens").GetInt32());
    }

    [Fact]
    public void Matcher_CountsReasoningTokens_AndRollsBack()
    {
        var tok = new FakeTokenizer();
        var constraint = new ReasoningBudgetConstraint(tok, ReasoningMarkers.Think, EndThink, budget: 2, startsInReasoning: false, [], inner: null);
        var m = (ReasoningBudgetMatcher)constraint.CreateMatcher();
        var mask = new TokenMask(tok.VocabSize);
        Assert.True(m.Accept('\n'));
        Assert.True(m.Accept(FakeTokenizer.Think));
        Assert.True(m.Accept('x'));
        Assert.True(m.Accept('y'));
        Assert.Equal(2, m.ReasoningTokens);
        Assert.False(m.IsComplete);
        m.FillAllowed(mask);
        Assert.Equal(1, mask.Count());
        Assert.True(mask.IsAllowed('<'));
        Assert.True(m.Accept('<'));
        m.FillAllowed(mask);
        Assert.True(mask.IsAllowed('/'));
        m.Rollback(2);
        Assert.Equal(1, m.ReasoningTokens);
        m.FillAllowed(mask);
        Assert.Equal(tok.VocabSize, mask.Count());
        foreach (int b in "y</think>"u8)
        {
            Assert.True(m.Accept(b));
        }

        Assert.True(m.IsComplete);
        m.FillAllowed(mask);
        Assert.Equal(tok.VocabSize, mask.Count());
    }

    [Fact]
    public void Matcher_AnAnswerWithoutReasoning_IsNotCapped()
    {
        var tok = new FakeTokenizer();
        var constraint = new ReasoningBudgetConstraint(tok, ReasoningMarkers.Think, EndThink, budget: 0, startsInReasoning: false, [], inner: null);
        var m = constraint.CreateMatcher();
        var mask = new TokenMask(tok.VocabSize);
        foreach (int b in "Hello <think> there"u8)
        {
            Assert.True(m.Accept(b));
            m.FillAllowed(mask);
            Assert.Equal(tok.VocabSize, mask.Count());
        }
    }

    [Fact]
    public void Matcher_EndsTheAnswerAtItsLimit_WithLength_AndRollsBack()
    {
        var tok = new FakeTokenizer();
        var constraint = new ReasoningBudgetConstraint(tok, ReasoningMarkers.Think, EndThink, budget: 10, startsInReasoning: false, [], inner: null,
            answerLimit: 3);
        var m = (ReasoningBudgetMatcher)constraint.CreateMatcher();
        Assert.True(m.Accept(FakeTokenizer.Think));
        foreach (int b in "xy</think>ab"u8)
        {
            Assert.True(m.Accept(b));
            Assert.False(m.IsTerminated);
        }

        Assert.Equal(2, m.AnswerTokens);
        Assert.True(m.Accept('c'));
        Assert.True(m.IsTerminated);
        Assert.True(m.IsAtLengthLimit);
        m.Rollback(1);
        Assert.False(m.IsTerminated);
        Assert.False(m.IsAtLengthLimit);
    }

    [Fact]
    public void Matcher_AnAnswerWithoutABlock_CountsFromItsFirstToken()
    {
        var tok = new FakeTokenizer();
        var constraint = new ReasoningBudgetConstraint(tok, ReasoningMarkers.Think, EndThink, budget: 10, startsInReasoning: false, [], inner: null,
            answerLimit: 2);
        var m = constraint.CreateMatcher();
        Assert.True(m.Accept('\n'));
        Assert.True(m.Accept('a'));
        Assert.False(m.IsTerminated);
        Assert.True(m.Accept('b'));
        Assert.True(m.IsTerminated);
        Assert.True(m.IsAtLengthLimit);
    }

    [Theory]
    [InlineData("""{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"max_tokens":10,"reasoning":{"max_tokens":20}}""")]
    [InlineData("""{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":10,"reasoning":{"effort":"high","max_tokens":20}}""")]
    public async Task OpenAiChat_ReasoningMaxTokens_IsTheBudget(string json)
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var (_, body) = await h.PostJson("/v1/chat/completions", json);
        var choice = body.GetProperty("choices")[0];
        Assert.Equal(new string('r', 20), choice.GetProperty("message").GetProperty("reasoning_content").GetString());
        Assert.Equal(new string('a', 10), choice.GetProperty("message").GetProperty("content").GetString());
        Assert.Equal("length", choice.GetProperty("finish_reason").GetString());
    }

    [Fact]
    public async Task OpenAiChat_NegativeBudget_IsABadRequest()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        var (status, _) = await h.PostJson("/v1/chat/completions", """{"model":"fake-model","messages":[{"role":"user","content":"hi"}],"reasoning":{"max_tokens":-1}}""");
        Assert.Equal(System.Net.HttpStatusCode.BadRequest, status);
    }

    [Fact]
    public async Task Responses_ReasoningMaxTokens_IsTheBudget()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var (_, body) = await h.PostJson("/v1/responses", """{"model":"fake-model","input":"hi","max_output_tokens":10,"reasoning":{"max_tokens":20}}""");
        Assert.Equal("incomplete", body.GetProperty("status").GetString());
        string text = string.Concat(body.GetProperty("output").EnumerateArray().Where(o => o.GetProperty("type").GetString() == "message")
            .SelectMany(o => o.GetProperty("content").EnumerateArray()).Select(p => p.GetProperty("text").GetString()));
        Assert.Equal(new string('a', 10), text);
    }

    [Fact]
    public async Task Anthropic_ThinkingThatEndsEarly_LeavesItsBudgetToTheAnswer()
    {
        // Anthropic's max_tokens bounds thinking and answer together (#2668 keeps it).
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: 5, answer: null);
        var (_, body) = await h.PostJson("/v1/messages",
            """{"model":"fake-model","max_tokens":30,"thinking":{"type":"enabled","budget_tokens":20},"messages":[{"role":"user","content":"hi"}]}""");
        var blocks = body.GetProperty("content").EnumerateArray().ToList();
        Assert.Equal(new string('a', 25), blocks.Single(b => b.GetProperty("type").GetString() == "text").GetProperty("text").GetString());
        Assert.Equal("max_tokens", body.GetProperty("stop_reason").GetString());
    }

    [Fact]
    public async Task Anthropic_BudgetTokens_LeaveTheRestOfMaxTokensToTheAnswer()
    {
        await using var h = await ApiHost.Create(mo: new ModelServiceOptions { ModelName = "fake-model" });
        h.Decoder.Next = Thinker(Think, EndThink, thoughts: null, answer: null);
        var (_, body) = await h.PostJson("/v1/messages",
            """{"model":"fake-model","max_tokens":30,"thinking":{"type":"enabled","budget_tokens":20},"messages":[{"role":"user","content":"hi"}]}""");
        var blocks = body.GetProperty("content").EnumerateArray().ToList();
        Assert.Equal(new string('r', 20), blocks.Single(b => b.GetProperty("type").GetString() == "thinking").GetProperty("thinking").GetString());
        Assert.Equal(new string('a', 10), blocks.Single(b => b.GetProperty("type").GetString() == "text").GetProperty("text").GetString());
        Assert.Equal("max_tokens", body.GetProperty("stop_reason").GetString());

        var (status, _) = await h.PostJson("/v1/messages",
            """{"model":"fake-model","max_tokens":20,"thinking":{"type":"enabled","budget_tokens":20},"messages":[{"role":"user","content":"hi"}]}""");
        Assert.Equal(System.Net.HttpStatusCode.BadRequest, status);
    }

    [Fact]
    public void MeaiProperty_SetsTheBudget()
    {
        var options = new Microsoft.Extensions.AI.ChatOptions
        {
            AdditionalProperties = new() { [Sharplight.Extensions.AI.ServingChatClient.ReasoningMaxTokensProperty] = 64 },
        };
        // Alone it keeps the template's default thinking (#2652).
        Assert.Equal(ChatReasoning.Default.WithMaxTokens(64), Sharplight.Extensions.AI.ServingChatClient.Reasoning(options, null));
        Assert.Equal(ChatReasoning.On.WithMaxTokens(64), Sharplight.Extensions.AI.ServingChatClient.Reasoning(options, ChatReasoning.On));
        options.Reasoning = new Microsoft.Extensions.AI.ReasoningOptions { Effort = Microsoft.Extensions.AI.ReasoningEffort.High };
        Assert.Equal(ChatReasoning.WithEffort("high").WithMaxTokens(64), Sharplight.Extensions.AI.ServingChatClient.Reasoning(options, null));
        options.Reasoning = new Microsoft.Extensions.AI.ReasoningOptions { Effort = Microsoft.Extensions.AI.ReasoningEffort.None };
        Assert.Same(ChatReasoning.Off, Sharplight.Extensions.AI.ServingChatClient.Reasoning(options, null));
        options.AdditionalProperties[Sharplight.Extensions.AI.ServingChatClient.ReasoningMaxTokensProperty] = JsonDocument.Parse("12").RootElement;
        options.Reasoning = null;
        Assert.Equal(12, Sharplight.Extensions.AI.ServingChatClient.Reasoning(options, ChatReasoning.WithEffort("low"))!.MaxTokens);
    }
}
