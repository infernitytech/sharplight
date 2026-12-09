using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>The open sequential engine (#1946): one request at a time per session, a bounded FIFO queue, sessions never merged into one step.</summary>
public class SequentialEngineTests
{
    private static SequentialEngine Engine(FakeBatchDecoder[] sessions, ChatModelOptions? options = null)
        => new(sessions, new FakeTokenizer(), options ?? new ChatModelOptions());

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

    /// <summary>
    /// #2725: the logits of a reproducible request's first token come from a one-row step whether the session held the prompt or not, so the
    /// same greedy request twice (the second computes only the last prompt row) takes the same arithmetic. A sampled request without a
    /// seed keeps the whole last chunk in one step.
    /// </summary>
    [Theory]
    [InlineData(0f, null, true)]
    [InlineData(0.8f, 7L, true)]
    [InlineData(0.8f, null, false)]
    public async Task LastPromptRow_OfAReproducibleRequest_RunsAlone(float temperature, long? seed, bool alone)
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("ok");
        using var e = Engine([d]);
        var request = Req("What is the capital of France?") with { Sampling = new SamplingOptions { Temperature = temperature, Seed = seed } };
        int n = request.PromptTokens.Length;
        var first = await e.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var prefill = d.Steps.Take(alone ? 2 : 1).Select(s => Assert.Single(s)).ToList();
        Assert.Equal(alone ? [(0, n - 1, false), (0, 1, true)] : [(0, n, true)], prefill);

        int before = d.Steps.Count;
        var again = await e.Submit(request, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(first.Text, again.Text);
        Assert.Equal(n - 1, again.Usage.CachedTokens);
        Assert.Equal((0, 1, true), Assert.Single(d.Steps[before]));
    }

    /// <summary>A one-token prompt and a prompt that generates nothing (warm-up) keep their single step.</summary>
    [Fact]
    public async Task LastPromptRow_OfAOneTokenPromptOrAWarmUp_TakesNoExtraStep()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("ok");
        using var e = Engine([d]);
        await e.Submit(new GenerationRequest { PromptTokens = new[] { FakeBatchDecoder.Marker }, MaxTokens = 4, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal((0, 1, true), Assert.Single(d.Steps[0]));

        int before = d.Steps.Count;
        var warm = Req("You are terse.") with { PromptOnly = true };
        await e.Submit(warm, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal((0, warm.PromptTokens.Length, false), Assert.Single(Assert.Single(d.Steps.Skip(before))));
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
    public async Task TwoSessions_RequestsSubmittedBeforeAnyWorkerLooks_RunSideBySide()
    {
        // #2352: both requests wait before a worker sees the queue. A worker that looks at the head first and leaves it to the session it prefers
        // must be woken again when that session takes it, or the second request waits for the first to end (here: forever, it never ends).
        for (int i = 0; i < 20; i++)
        {
            var a = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(1) };
            var b = new FakeBatchDecoder(1, batches: false) { StepDelay = TimeSpan.FromMilliseconds(1) };
            a.Script("x", loop: true);
            b.Script("x", loop: true);
            using var e = Engine([a, b], new ChatModelOptions { MaxConcurrentRequests = 2 });
            GenerationHandle first, second;
            lock (e.Gate)
            {
                first = e.Submit(Req("p0", max: 1_000_000), TestContext.Current.CancellationToken);
                second = e.Submit(Req("p1", max: 1_000_000), TestContext.Current.CancellationToken);
            }

            Assert.True(await T.WaitUntil(() => e.GetMetrics().ActiveSequences == 2), $"run {i}: the second request did not start");
            first.Cancel();
            second.Cancel();
            Assert.Equal(FinishReason.Cancelled, (await first.CompleteAsync(TestContext.Current.CancellationToken)).Finish);
            Assert.Equal(FinishReason.Cancelled, (await second.CompleteAsync(TestContext.Current.CancellationToken)).Finish);
        }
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
    public async Task NextTurn_RunsOnTheSessionThatHoldsItsContext()
    {
        // #2320: with several sessions, the one whose context the prompt continues takes the request, whichever worker wakes first.
        var a = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        var b = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        var c = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        foreach (var d in new[] { a, b, c })
        {
            d.Script("ok");
        }

        using var e = Engine([a, b, c]);
        int[] turn = Req("hello").PromptTokens.ToArray();
        for (int i = 0; i < 12; i++)
        {
            var r = await e.Submit(new GenerationRequest { PromptTokens = turn, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
                TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Equal("ok", r.Text);
            Assert.Equal(i == 0 ? 0 : turn.Length - T.Prompt(" more").Length, r.Usage.CachedTokens);
            turn = [.. turn, .. "ok"u8.ToArray().Select(ch => (int)ch), .. T.Prompt(" more")];
        }

        Assert.Single(new[] { a, b, c }, d => d.Steps.Count > 0);
    }

    [Fact]
    public async Task PromptOnly_ComputesThePromptWithoutLogits_AndARepeatedOneNothing()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        d.Script("ok");
        using var e = Engine([d]);
        var prompt = Req("hello") with { PromptOnly = true, MaxTokens = 1 };
        var r1 = await e.Submit(prompt, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Length, r1.Finish);
        Assert.Equal("", r1.Text);
        Assert.Equal(0, r1.Usage.CompletionTokens);
        Assert.Equal(0, r1.Usage.CachedTokens);
        Assert.All(d.Steps, step => Assert.All(step, input => Assert.False(input.Logits)));
        int steps = d.Steps.Count;

        var r2 = await e.Submit(prompt, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(FinishReason.Length, r2.Finish);
        Assert.Equal(prompt.PromptTokens.Length, r2.Usage.CachedTokens);
        Assert.Equal(steps, d.Steps.Count);
        Assert.Empty(d.Resets);

        // A request that generates continues the prompt: its last token is computed for the logits, which a decoder that only appends cannot
        // do on the kept context, so the same prompt starts over, and a longer one continues.
        int[] longer = [.. prompt.PromptTokens.ToArray(), .. T.Prompt(" more")];
        var r3 = await e.Submit(new GenerationRequest { PromptTokens = longer, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r3.Text);
        Assert.Equal(prompt.PromptTokens.Length, r3.Usage.CachedTokens);
    }

    [Fact]
    public async Task TruncatingSession_KeepsTheCommonStart_OfTheSamePromptAndOfAnotherConversation()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: true);
        d.Script("ok");
        using var e = Engine([d]);
        var first = Req("hello");
        int n = first.PromptTokens.Length;
        await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        // The same prompt again (#2345): everything but its last token, which is computed for the logits.
        var again = await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", again.Text);
        Assert.Equal(n - 1, again.Usage.CachedTokens);
        Assert.Equal((0, n - 1), d.Truncations[^1]);
        // Another prompt with the same start, on a context that holds the first one's answer.
        int[] other = [.. first.PromptTokens.ToArray().AsSpan(0, 3), 77, FakeBatchDecoder.Marker];
        var r = await e.Submit(new GenerationRequest { PromptTokens = other, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r.Text);
        Assert.Equal(3, r.Usage.CachedTokens);
        Assert.Equal(other, d.Context(0).Take(other.Length));
        Assert.Empty(d.Resets);
    }

    [Fact]
    public async Task TruncationThatKeepsLess_ComputesThePromptFromWhatTheDecoderKept()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: true);
        d.Script("ok");
        using var e = Engine([d]);
        var first = Req("hello there");
        int n = first.PromptTokens.Length;
        await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        // A decoder may keep less than asked (a paged block's start; a session whose window ring no longer holds the keys starts over).
        d.TruncateKeeps = length => Math.Min(length, 2);
        var partly = await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", partly.Text);
        Assert.Equal(2, partly.Usage.CachedTokens);
        Assert.Equal(first.PromptTokens.ToArray(), d.Context(0).Take(n));

        d.TruncateKeeps = _ => 0;
        var none = await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", none.Text);
        Assert.Equal(0, none.Usage.CachedTokens);
        Assert.Equal(first.PromptTokens.ToArray(), d.Context(0).Take(n));
        // The next turn continues the recomputed context.
        d.TruncateKeeps = null;
        int[] turn = [.. first.PromptTokens.ToArray(), .. "ok"u8.ToArray().Select(c => (int)c), .. T.Prompt(" more")];
        var next = await e.Submit(new GenerationRequest { PromptTokens = turn, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(n + 2, next.Usage.CachedTokens);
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
