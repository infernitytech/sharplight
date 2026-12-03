using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>The prefix cache is partitioned by <see cref="GenerationRequestBase.CachePartition"/>: no reuse or block sharing across scopes.</summary>
public sealed class CachePartitionTests
{
    private static GenerationRequest Req(string prompt, string? partition) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = 100, Sampling = SamplingOptions.Greedy, CachePartition = partition,
    };

    [Fact]
    public async Task IdenticalPromptsOfDifferentScopes_DoNotShareSlotContexts()
    {
        var d = new FakeBatchDecoder(2);
        d.Script("r");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req("the same long prompt", "scope-a"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var other = await e.Submit(Req("the same long prompt", "scope-b"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var same = await e.Submit(Req("the same long prompt", "scope-a"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, other.Usage.CachedTokens);
        Assert.True(same.Usage.CachedTokens > 0);
    }

    [Fact]
    public async Task TheDefaultScopeIsUnchanged()
    {
        var d = new FakeBatchDecoder(1);
        d.Script("r");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var p = T.Prompt("same prompt");
        await e.Submit(new GenerationRequest { PromptTokens = p }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r = await e.Submit(new GenerationRequest { PromptTokens = p }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(p.Length - 1, r.Usage.CachedTokens);
    }

    [Fact]
    public async Task PagedBlocksAreNotSharedAcrossScopes()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: 4, kvBlocks: 64) { StepDelay = TimeSpan.FromMilliseconds(2) };
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string system = new('s', 37);
        var first = e.Submit(Req(system + "A", "scope-a"), TestContext.Current.CancellationToken);
        Assert.True(await T.WaitUntil(() => d.Steps.Count >= 2));
        var second = e.Submit(Req(system + "B", "scope-b"), TestContext.Current.CancellationToken);
        var rs = await Task.WhenAll(first.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken), second.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken));
        Assert.Equal(0, rs[1].Usage.CachedTokens);
        Assert.Equal(0, e.GetMetrics().SharedPrefixTokens);

        var third = await e.Submit(Req(system + "C", "scope-a"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.True(third.Usage.CachedTokens >= 36);
    }
}
