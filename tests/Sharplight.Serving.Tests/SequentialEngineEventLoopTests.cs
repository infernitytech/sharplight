using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The sequential engine's event-loop mode (#2140), forced on a host with threads: what single-threaded WebAssembly runs. The sessions are async
/// work items instead of threads; requests, streaming, multi-turn prefix reuse, cancellation, queueing, drain and dispose behave as on threads.
/// </summary>
public class SequentialEngineEventLoopTests
{
    private static SequentialEngine Engine(FakeBatchDecoder[] sessions, ChatModelOptions? options = null)
        => new(sessions, new FakeTokenizer(), options ?? new ChatModelOptions(), eventLoop: true);

    private static GenerationRequest Req(string prompt, int max = 100) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    [Fact]
    public async Task StartsNoThread_AndStreamsTheReply()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("hello");
        using var e = Engine([d]);
        Assert.True(e.EventLoop);
        var text = "";
        GenerationChunk? last = null;
        await foreach (var chunk in e.Submit(Req("hi"), TestContext.Current.CancellationToken).ReadAllAsync(TestContext.Current.CancellationToken))
        {
            text += chunk.Text;
            last = chunk;
        }

        Assert.Equal("hello", text);
        Assert.Equal(FinishReason.Stop, last!.Finish);
        Assert.Equal(new GenerationUsage(3, 5, 0), last.Usage);
    }

    [Fact]
    public async Task NextTurn_ContinuesTheSessionsContext()
    {
        var d = new FakeBatchDecoder(1, batches: false, canTruncate: false);
        d.Script("ok");
        using var e = Engine([d]);
        var first = Req("hello");
        Assert.Equal("ok", (await e.Submit(first, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Text);
        int[] turn = [.. first.PromptTokens.ToArray(), .. "ok"u8.ToArray().Select(c => (int)c), .. T.Prompt(" more")];
        var r2 = await e.Submit(new GenerationRequest { PromptTokens = turn, MaxTokens = 10, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", r2.Text);
        Assert.Equal(first.PromptTokens.Length + 2, r2.Usage.CachedTokens);
    }

    [Fact]
    public async Task Cancel_EndsTheRunningRequest_AndTheSessionServesTheNext()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("x", loop: true);
        using var e = Engine([d]);
        var running = e.Submit(Req("a", max: 100_000), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => d.Steps.Count > 3));
        running.Cancel();
        Assert.Equal(FinishReason.Cancelled, (await running.CompleteAsync(TestContext.Current.CancellationToken)).Finish);
        var next = await e.Submit(Req("b", max: 3), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("xxx", next.Text);
        Assert.Equal(FinishReason.Length, next.Finish);
    }

    [Fact]
    public async Task QueuedRequests_RunInOrder_OnTwoSessions()
    {
        var a = new FakeBatchDecoder(1, batches: false);
        var b = new FakeBatchDecoder(1, batches: false);
        a.Script("0123456789");
        b.Script("0123456789");
        using var e = Engine([a, b], new ChatModelOptions { MaxConcurrentRequests = 2 });
        var handles = Enumerable.Range(0, 5).Select(i => e.Submit(Req("p" + i), TestContext.Current.CancellationToken)).ToList();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync(TestContext.Current.CancellationToken)));
        Assert.All(results, r => Assert.Equal("0123456789", r.Text));
        Assert.NotEmpty(a.Steps);
        Assert.All(a.Steps.Concat(b.Steps), s => Assert.Single(s));
    }

    [Fact]
    public async Task Drain_WaitsForRunningAndQueued_ThenDisposeEndsTheWorkers()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("abc");
        var e = Engine([d]);
        var h1 = e.Submit(Req("a"), TestContext.Current.CancellationToken);
        var h2 = e.Submit(Req("b"), TestContext.Current.CancellationToken);
        Assert.True(await e.DrainAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        Assert.Equal("abc", (await h1.CompleteAsync(TestContext.Current.CancellationToken)).Text);
        Assert.Equal("abc", (await h2.CompleteAsync(TestContext.Current.CancellationToken)).Text);
        Assert.Throws<EngineStoppedException>(() => e.Submit(Req("c"), TestContext.Current.CancellationToken));
        e.Dispose();
        Assert.True(d.Disposed);
    }

    [Fact]
    public async Task Dispose_CancelsTheRunningRequest()
    {
        var d = new FakeBatchDecoder(1, batches: false);
        d.Script("x", loop: true);
        var e = Engine([d]);
        var running = e.Submit(Req("a", max: 100_000), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => d.Steps.Count > 2));
        e.Dispose();
        Assert.Equal(FinishReason.Cancelled, (await running.CompleteAsync(TestContext.Current.CancellationToken)).Finish);
    }
}
