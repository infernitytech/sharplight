using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Llm.Serving.Speculative;

namespace Sharplight.Serving.Tests;

/// <summary>The open sequential engine (#1946): one request at a time per session, a bounded FIFO queue, sessions never merged into one step.</summary>
public class SequentialEngineTests
{
    private static SequentialEngine Engine(FakeBatchDecoder[] sessions, ChatModelOptions? options = null, ISpeculator?[]? speculators = null)
        => new(sessions, speculators ?? new ISpeculator?[sessions.Length], new FakeTokenizer(), options ?? new ChatModelOptions());

    private static GenerationRequest Req(string prompt, int max = 100, IReadOnlyList<string>? stops = null) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy, StopStrings = stops ?? [],
    };

    [Fact]
    public async Task SingleRequest_ProducesScriptedReply_AndUsage()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("hello");
        using var e = Engine([d]);
        var r = await e.Submit(Req("hi"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("hello", r.Text);
        Assert.Equal(FinishReason.Stop, r.Finish);
        Assert.Equal(new GenerationUsage(3, 5, 0), r.Usage);
        Assert.Equal(1, e.MaxConcurrentRequests);
    }

    [Fact]
    public async Task Requests_RunOneAtATime_InSubmissionOrder()
    {
        var d = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(1) };
        d.Script("abcdef");
        using var e = Engine([d]);
        var finished = new List<int>();
        var tasks = Enumerable.Range(0, 4).Select(async i =>
        {
            var r = await e.Submit(Req("q" + i), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            lock (finished)
            {
                finished.Add(i);
            }

            return r;
        }).ToList();
        var results = await Task.WhenAll(tasks);
        Assert.All(results, r => Assert.Equal("abcdef", r.Text));
        Assert.Equal([0, 1, 2, 3], finished);
        // Never two sequences in one step.
        Assert.All(d.Steps, s => Assert.Single(s));
    }

    [Fact]
    public async Task QueueFull_RefusesPastTheLimit()
    {
        var d = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(2) };
        d.Script("x", loop: true);
        using var e = Engine([d], new ChatModelOptions { MaxQueue = 1 });
        var running = e.Submit(Req("a", max: 100_000), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => e.GetMetrics().ActiveSequences == 1));
        var waiting = e.Submit(Req("b"), TestContext.Current.CancellationToken);
        Assert.Throws<QueueFullException>(() => e.Submit(Req("c"), TestContext.Current.CancellationToken));
        Assert.Equal(1, e.GetMetrics().QueueDepth);
        waiting.Cancel();
        running.Cancel();
        var r = await waiting.CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Cancelled, r.Finish);
        Assert.Equal(FinishReason.Cancelled, (await running.CompleteAsync(TestContext.Current.CancellationToken)).Finish);
    }

    [Fact]
    public async Task TwoSessions_RunSideBySide_EachStepOneSequence()
    {
        var a = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(2) };
        var b = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(2) };
        a.Script("0123456789");
        b.Script("0123456789");
        using var e = Engine([a, b], new ChatModelOptions { MaxConcurrentRequests = 2 });
        Assert.Equal(2, e.MaxConcurrentRequests);
        var first = e.Submit(Req("p0"), TestContext.Current.CancellationToken);
        var second = e.Submit(Req("p1"), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => e.GetMetrics().ActiveSequences == 2));
        var rs = await Task.WhenAll(first.CompleteAsync(TestContext.Current.CancellationToken), second.CompleteAsync(TestContext.Current.CancellationToken));
        Assert.All(rs, r => Assert.Equal("0123456789", r.Text));
        Assert.NotEmpty(a.Steps);
        Assert.NotEmpty(b.Steps);
        Assert.All(a.Steps.Concat(b.Steps), s => Assert.Single(s));
    }

    [Fact]
    public async Task NextTurn_ContinuesTheSessionsContext()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        d.Script("ok");
        using var e = Engine([d]);
        var first = Req("hello");
        var r1 = await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r1.Text);
        // The next turn repeats the first prompt and its reply ("ok" plus the stop marker the fake fed): the context is continued.
        int[] turn = [.. first.PromptTokens.ToArray(), .. "ok"u8.ToArray().Select(c => (int)c), .. T.Prompt(" more")];
        var r2 = await e.Submit(new GenerationRequest { PromptTokens = turn, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r2.Text);
        Assert.Equal(first.PromptTokens.Length + 2, r2.Usage.CachedTokens);
    }

    [Fact]
    public async Task AnotherPrompt_StartsFromAnEmptyContext()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        d.Script("ok");
        using var e = Engine([d]);
        await e.Submit(Req("hello"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r = await e.Submit(Req("other"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r.Text);
        Assert.Equal(0, r.Usage.CachedTokens);
        Assert.NotEmpty(d.Resets);
    }

    [Fact]
    public async Task Speculation_VerifiesDraftsOfOneSequence_SameText()
    {
        static int MostLikely(IReadOnlyList<int> c) => (c[^1] + 1) % 256;
        var plain = new FakeBatchDecoder(1, batches: false);
        plain.Script("abcdefghijklmnop");
        using var e0 = Engine([plain]);
        var expected = await e0.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);

        var d = new FakeBatchDecoder(1, batches: false, maxLogitsRows: 4);
        d.Script("abcdefghijklmnop");
        using var e = Engine([d], speculators: [new GreedyGuessSpeculator(3, MostLikely)]);
        Assert.True(e.Speculates);
        var r = await e.Submit(Req("x"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(expected.Text, r.Text);
        var m = e.GetMetrics();
        Assert.True(m.DraftTokens > 0);
        Assert.True(m.AcceptedDraftTokens > 0);
        // Fewer steps than one per token, and each still carries one sequence.
        Assert.True(d.Steps.Count < plain.Steps.Count, $"{d.Steps.Count} vs {plain.Steps.Count}");
        Assert.All(d.Steps, s => Assert.Single(s));
    }

    [Fact]
    public async Task StopString_EndsTheReply()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("hello world");
        using var e = Engine([d]);
        var r = await e.Submit(Req("hi", stops: [" wor"]), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("hello", r.Text);
        Assert.Equal(" wor", r.StopSequence);
    }

    [Fact]
    public async Task Drain_WaitsForRunningAndQueued_ThenRefuses()
    {
        var d = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(1) };
        d.Script("abc");
        using var e = Engine([d]);
        var h1 = e.Submit(Req("a"), TestContext.Current.CancellationToken);
        var h2 = e.Submit(Req("b"), TestContext.Current.CancellationToken);
        Assert.True(await e.DrainAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        Assert.Equal("abc", (await h1.CompleteAsync(TestContext.Current.CancellationToken)).Text);
        Assert.Equal("abc", (await h2.CompleteAsync(TestContext.Current.CancellationToken)).Text);
        Assert.True(e.IsDraining);
        Assert.Throws<EngineStoppedException>(() => e.Submit(Req("c"), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task FailedStep_EndsOnlyThatRequest_AndResetsTheSession()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("abc");
        int failAt = 2;
        d.Fault = step =>
        {
            if (step == failAt)
            {
                throw new InvalidOperationException("boom");
            }
        };
        using var e = Engine([d]);
        var r = await e.Submit(Req("a"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Error, r.Finish);
        Assert.Contains("boom", r.Failure!.Message);
        var ok = await e.Submit(Req("a"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("abc", ok.Text);
        Assert.Equal(0, ok.Usage.CachedTokens);
    }

    [Fact]
    public void Factory_DefaultsToOneSession()
    {
        Assert.Equal(1, SequentialEngineFactory.SessionsFor(new ChatModelOptions()));
        Assert.Equal(3, SequentialEngineFactory.SessionsFor(new ChatModelOptions { MaxConcurrentRequests = 3 }));
        Assert.Equal("sequential", SequentialEngineFactory.Default.Name);
    }
}
