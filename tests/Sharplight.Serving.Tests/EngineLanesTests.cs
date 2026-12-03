using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Speculative;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Decode micro-batches: an engine over several decoders runs one scheduler lane per decoder (#56). Requests spread over the lanes, a
/// prompt prefix stays on its lane while the lanes are balanced, and metrics, slots and shutdown cover all lanes.
/// </summary>
public sealed class EngineLanesTests
{
    private static GenerationRequest Req(string prompt, int maxTokens = 100) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = maxTokens, Sampling = SamplingOptions.Greedy,
    };

    [Fact]
    public async Task RequestsSpreadOverTheLanesAndEachStepsOnItsOwn()
    {
        var decoders = new[] { new FakeBatchDecoder(2) { StepDelay = TimeSpan.FromMilliseconds(5) }, new FakeBatchDecoder(2) { StepDelay = TimeSpan.FromMilliseconds(5) } };
        foreach (var d in decoders)
        {
            d.Script("hello world");
        }

        using var e = new InferenceEngine(decoders, new FakeTokenizer());
        Assert.Equal(2, e.LaneCount);
        Assert.Equal(4, e.SlotCount);
        var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req($"prompt number {i}"))).ToArray();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync()));
        Assert.All(results, r => Assert.Equal("hello world", r.Text));
        Assert.All(decoders, d => Assert.NotEmpty(d.Steps));
        // Four requests on four slots: no lane ran more than its two at once.
        Assert.All(decoders, d => Assert.All(d.Steps, s => Assert.True(s.Select(x => x.Slot).Distinct().Count() <= 2)));
        Assert.Equal(4, handles.Select(h => h.Id).Distinct().Count());

        var m = e.GetMetrics();
        Assert.Equal(4, m.SlotCount);
        Assert.Equal(4, m.RequestsSubmitted);
        Assert.Equal(4, m.RequestsFinished[FinishReason.Stop]);
        Assert.Equal(decoders.Sum(d => d.Steps.Count), m.Steps);
    }

    [Fact]
    public async Task APromptPrefixReturnsToItsLane()
    {
        var decoders = new[] { new FakeBatchDecoder(2), new FakeBatchDecoder(2) };
        foreach (var d in decoders)
        {
            d.Script("r");
        }

        using var e = new InferenceEngine(decoders, new FakeTokenizer());
        string system = new('s', 80);
        await e.Submit(Req(system + " first question"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(system + " second question"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        // The second prompt shares its first 64 tokens with the first, so it ran on the same lane and found its prefix cached.
        Assert.True(second.Usage.CachedTokens >= 64, $"cached {second.Usage.CachedTokens}");
        Assert.Single(decoders, d => d.Steps.Count > 0);
    }

    [Fact]
    public async Task ABusyPreferredLaneGivesWayToTheLeastLoaded()
    {
        var decoders = new[] { new FakeBatchDecoder(4) { StepDelay = TimeSpan.FromMilliseconds(5) }, new FakeBatchDecoder(4) { StepDelay = TimeSpan.FromMilliseconds(5) } };
        foreach (var d in decoders)
        {
            d.Script("abcdefghij", loop: true);
        }

        using var e = new InferenceEngine(decoders, new FakeTokenizer());
        // Same first tokens: all prefer one lane, but beyond one slot of imbalance (a quarter of 4) the other lane takes them.
        string system = new('s', 80);
        var handles = Enumerable.Range(0, 6).Select(i => e.Submit(Req(system + i, maxTokens: 40))).ToArray();
        await Task.WhenAll(handles.Select(h => h.CompleteAsync()));
        Assert.All(decoders, d => Assert.NotEmpty(d.Steps));
    }

    [Fact]
    public async Task AFullPreferredLaneTakesNoMoreRequestsWhileAnotherHasRoom()
    {
        var decoders = new[] { new FakeBatchDecoder(2) { StepDelay = TimeSpan.FromMilliseconds(5) }, new FakeBatchDecoder(2) { StepDelay = TimeSpan.FromMilliseconds(5) } };
        foreach (var d in decoders)
        {
            d.Script("abcdefghij", loop: true);
        }

        using var e = new InferenceEngine(decoders, new FakeTokenizer());
        e.PauseAdmission();
        string system = new('s', 80);
        var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req(system + i, maxTokens: 20))).ToArray();
        e.ResumeAdmission();
        var results = await Task.WhenAll(handles.Select(h => h.CompleteAsync()));
        // Two requests per lane, so none waited for a slot: every lane ran two sequences side by side.
        Assert.All(decoders, d => Assert.Contains(d.Steps, s => s.Select(x => x.Slot).Distinct().Count() == 2));
        Assert.All(results, r => Assert.Equal(20, r.Usage.CompletionTokens));
    }

    [Fact]
    public async Task DrainAndDisposeCoverEveryLane()
    {
        var decoders = new[] { new FakeBatchDecoder(1) { StepDelay = TimeSpan.FromMilliseconds(2) }, new FakeBatchDecoder(1) { StepDelay = TimeSpan.FromMilliseconds(2) } };
        foreach (var d in decoders)
        {
            d.Script("some reply");
        }

        var e = new InferenceEngine(decoders, new FakeTokenizer());
        var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req($"request {i}"))).ToArray();
        Assert.True(await e.DrainAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken));
        Assert.True(e.IsDraining);
        Assert.All(await Task.WhenAll(handles.Select(h => h.CompleteAsync())), r => Assert.Equal(FinishReason.Stop, r.Finish));
        Assert.Throws<EngineStoppedException>(() => e.Submit(Req("late"), TestContext.Current.CancellationToken));
        e.Dispose();
        Assert.All(decoders, d => Assert.True(d.Disposed));
    }

    [Fact]
    public void LanesDoNotSpeculate()
    {
        var decoders = new[] { new FakeBatchDecoder(1), new FakeBatchDecoder(1) };
        Assert.Throws<ArgumentException>(() => new InferenceEngine(decoders, new FakeTokenizer(), new EngineOptions { Speculator = new NgramSpeculator() }));
        Assert.Throws<ArgumentException>(() => new InferenceEngine(Array.Empty<IBatchDecoder>(), new FakeTokenizer()));
    }
}
