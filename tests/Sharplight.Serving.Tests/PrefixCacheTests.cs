using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Prefix caching by block content over a paged KV cache (<see cref="FakeBatchDecoder"/> on the engine's <see cref="KvBlockCache"/>):
/// cached blocks outlive the slots that computed them, namespaces (partition and salt) and non-text content keep prefixes apart,
/// prompts attach blocks mid-prompt and wait for blocks another prompt is computing, preempted sequences take their blocks back,
/// and models with recurrent state attach blocks together with state snapshots.
/// </summary>
public sealed class PrefixCacheTests
{
    private static GenerationRequest Req(string prompt, string? partition = null, string? salt = null, int max = 4) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy, CachePartition = partition, CacheSalt = salt,
    };

    private static readonly string System = new('s', 64);

    /// <summary>A device where a pass is cheap next to the rows it computes (a large model): waiting and snapshots pay.</summary>
    private static StepCostModel CostlyRows() => new(fixedMs: 1, perRowMs: 1, copyMs: 0, frozen: true);

    /// <summary>A device where rows are nearly free next to a pass (a small model): recomputing pays.</summary>
    private static StepCostModel CheapRows() => new(fixedMs: 100, perRowMs: 0.001, copyMs: 0.01, frozen: true);

    [Fact]
    public async Task CachedBlocks_OutliveTheSlotThatComputedThem()
    {
        // One slot: the second prompt takes the slot, yet the first prompt's blocks stay cached in the pool for the third.
        var d = new FakeBatchDecoder(1, kvBlockSize: 4, kvBlocks: 64);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var other = await e.Submit(Req(new string('x', 40)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var again = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, other.Usage.CachedTokens);
        Assert.Equal(64, again.Usage.CachedTokens);
        Assert.Equal("0123", again.Text);
        var m = e.GetMetrics();
        Assert.Equal(64, m.SharedPrefixTokens);
        Assert.Equal(16, m.SharedPrefixBlocks);
        Assert.True(m.KvBlocksCached > 0);
    }

    [Theory]
    [InlineData("a", null, "b", null)]
    [InlineData(null, "s1", null, "s2")]
    [InlineData("a", "s", "b", "s")]
    [InlineData(null, null, "", null)]
    public async Task DifferentNamespaces_NeverShareBlocks(string? p1, string? s1, string? p2, string? s2)
    {
        var d = new FakeBatchDecoder(1, kvBlockSize: 4, kvBlocks: 64);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A", p1, s1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var other = await e.Submit(Req(System + "B", p2, s2), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var same = await e.Submit(Req(System + "C", p1, s1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, other.Usage.CachedTokens);
        Assert.True(same.Usage.CachedTokens >= 64);
    }

    [Fact]
    public async Task ConcurrentNamespaces_NeverShareBlocksOrWaitForEachOther()
    {
        var d = new FakeBatchDecoder(4, kvBlockSize: 4, kvBlocks: 128) { StepDelay = TimeSpan.FromMilliseconds(1) };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 8 });
        var hs = new[] { "a", "b", "c", "d" }.Select(p => e.Submit(Req(System + p, partition: p))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(0, r.Usage.CachedTokens));
        Assert.Equal(0, e.GetMetrics().SharedPrefixTokens);
    }

    [Fact]
    public async Task DifferentPromptContent_DoesNotShareTheBlocksItOverlaps()
    {
        var d = new FakeBatchDecoder(1, kvBlockSize: 4, kvBlocks: 64);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        // The same placeholder tokens at positions 32..47 stand for two different images.
        GenerationRequest WithImage(UInt128 image) => Req(System + "A") with { PromptContent = [new PromptContentKey(32, 16, image)] };
        await e.Submit(WithImage(1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var other = await e.Submit(WithImage(2), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var same = await e.Submit(WithImage(1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(32, other.Usage.CachedTokens);   // the blocks before the image
        Assert.True(same.Usage.CachedTokens >= 64);
    }

    [Fact]
    public async Task BypassPrefixCache_ComputesThePrompt_AndLeavesItsBlocks()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: 4, kvBlocks: 64);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var bypass = await e.Submit(Req(System + "A") with { BypassPrefixCache = true }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, bypass.Usage.CachedTokens);
        Assert.Equal("0123", bypass.Text);
        var after = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.True(after.Usage.CachedTokens >= 64);
    }

    [Fact]
    public async Task ConcurrentPrompts_WaitForBlocksAnotherPromptComputes_InsteadOfComputingThemTwice()
    {
        // Eight prompts with one long shared prefix arrive together; prefill runs in chunks of 16 rows. Only the first computes the
        // prefix; the others attach its blocks as they are published.
        var d = new FakeBatchDecoder(8, kvBlockSize: 4, kvBlocks: 256, maxBatchTokens: 64);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, StepCost = CostlyRows() });
        string prefix = new('s', 128);
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req(prefix + (char)('a' + i)))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123", r.Text));
        Assert.Equal(7, rs.Count(r => r.Usage.CachedTokens >= 128));
        int promptRows = d.Steps.Sum(s => s.Where(x => x.Rows > 1 || !x.Logits).Sum(x => x.Rows));
        Assert.True(promptRows < 2 * 130, $"prompt rows {promptRows}: the prefix was computed more than once");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(6)]
    public async Task ConcurrentPrompts_AdmittedAStepApart_StillComputeTheSharedPrefixOnce(int first)
    {
        // #535: the same eight prompts, of which the first few are admitted one step before the others (as when they arrive while the
        // engine thread runs). Computing the shared rows takes the co-admitted prompts as many passes as waiting for the first one's
        // blocks, so they wait too, also when only 2-4 requests run when they decide.
        var d = new FakeBatchDecoder(8, kvBlockSize: 4, kvBlocks: 256, maxBatchTokens: 64) { StepDelay = TimeSpan.FromMilliseconds(10) };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, StepCost = CostlyRows() });
        string prefix = new('s', 128);
        e.PauseAdmission();
        var hs = Enumerable.Range(0, first).Select(i => e.Submit(Req(prefix + (char)('a' + i)))).ToList();
        e.ResumeAdmission();
        while (d.Steps.Count == 0)
        {
            await Task.Delay(1, TestContext.Current.CancellationToken);
        }

        e.PauseAdmission();
        hs.AddRange(Enumerable.Range(first, 8 - first).Select(i => e.Submit(Req(prefix + (char)('a' + i)))));
        e.ResumeAdmission();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123", r.Text));
        Assert.Equal(7, rs.Count(r => r.Usage.CachedTokens >= 128));
        int promptRows = d.Steps.Sum(s => s.Where(x => x.Rows > 1 || !x.Logits).Sum(x => x.Rows));
        Assert.True(promptRows < 2 * 130, $"prompt rows {promptRows}: the prefix was computed more than once");
    }

    [Fact]
    public async Task ConcurrentPrompts_RecomputeASharedPrefix_WhenThatCostsLessThanWaitingAPass()
    {
        // The same eight prompts where a pass costs far more than the rows: every prompt computes the prefix in the first step and
        // gets its first token there, instead of waiting a pass for the first prompt's blocks. The prompts arrive in one admission pass
        // (#1382): submitted one by one, the engine thread could start a step after the first few, and the rest join steps later.
        var d = new FakeBatchDecoder(8, kvBlockSize: 4, kvBlocks: 512, maxBatchTokens: 2048);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CheapRows() });
        string prefix = new('s', 128);
        e.PauseAdmission();
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req(prefix + (char)('a' + i)))).ToList();
        e.ResumeAdmission();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123", r.Text));
        var prompts = d.Steps.SelectMany((s, i) => s.Where(x => x.Rows > 1).Select(x => i)).ToList();
        Assert.True(prompts.Distinct().Count() <= 2, $"prompt chunks ran in steps {string.Join(",", prompts)}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task SamplesOfOnePrompt_ForkItsContext_CopyOnWrite(bool canTruncate)
    {
        // n = 4 samples of one prompt (as the chat API submits them): the prompt is computed once; the other three fork the context at
        // the first token, sharing its blocks, and the partly filled last block is copied when the sequences write into it.
        var d = new FakeBatchDecoder(4, canTruncate: canTruncate, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: canTruncate ? 0 : 4);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string prompt = new('p', 41);
        // The samples arrive in one admission pass (#760): admitted one by one, the first could finish its prompt before the others are
        // submitted, and they would attach its cached prefix instead of forking.
        e.PauseAdmission();
        var hs = Enumerable.Range(0, 4).Select(_ => e.Submit(Req(prompt, max: 10))).ToList();
        e.ResumeAdmission();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123456789", r.Text));
        Assert.Equal(3, d.Forks);
        Assert.Equal(3, e.GetMetrics().ForkedSequences);
        Assert.Equal(3, rs.Count(r => r.Usage.CachedTokens == r.Usage.PromptTokens));
        int promptRows = d.Steps.Sum(s => s.Where(x => x.Rows > 1).Sum(x => x.Rows));
        Assert.Equal(42, promptRows);
        Assert.True(d.KvRowCopies > 0, "the shared partial block was never copied");
    }

    [Fact]
    public async Task Followers_ComputeTheirPrompt_WhenTheLeaderIsCancelled()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: 4, kvBlocks: 128, maxBatchTokens: 8) { StepDelay = TimeSpan.FromMilliseconds(2) };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string prompt = new('p', 80);
        var leader = e.Submit(Req(prompt), TestContext.Current.CancellationToken);
        var follower = e.Submit(Req(prompt), TestContext.Current.CancellationToken);
        await Task.Delay(20, TestContext.Current.CancellationToken);
        leader.Cancel();
        var r = await follower.CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", r.Text);
    }

    [Fact]
    public async Task PreemptedSequences_TakeTheirCachedBlocksBack()
    {
        // As GrowingSequences_ArePreempted_AndRecomputed: the newer sequence is preempted, and its blocks are still cached when it
        // resumes, so it recomputes less than its whole context.
        var d = new FakeBatchDecoder(2, kvBlockSize: 4, kvBlocks: 9);
        d.Script("0123456789abcdefghij");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var a = e.Submit(Req("pa", max: 20), TestContext.Current.CancellationToken);
        var b = e.Submit(Req("pb", max: 20), TestContext.Current.CancellationToken);
        var rs = await Task.WhenAll(a.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken), b.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken));
        Assert.All(rs, r => Assert.Equal("0123456789abcdefghij", r.Text));
        var m = e.GetMetrics();
        Assert.True(m.Preemptions >= 1);
        Assert.True(m.SharedPrefixTokens > 0, "the preempted context's cached blocks were not attached again");
    }

    [Fact]
    public void EvictionOrder_TailBlocksGoBeforePrefixBlocks()
    {
        var kv = new KvBlockCache(2, 4, 6, 8);
        kv.Grow(0, 12);                                  // blocks 0, 1, 2 for slot 0
        kv.Publish(0, 0, [10, 11, 12]);
        kv.Release(0, 0);                                // released last-first: queue = 3, 4, 5 (empty) then 2, 1, 0 (cached)
        Assert.Equal(3, kv.Cached);
        kv.Grow(1, 16);                                  // four blocks: the three empty ones, then the oldest cached: the tail block
        Assert.Equal(1, kv.Evictions);
        Assert.Equal(2, kv.Find([10, 11, 12], out _));   // the prefix blocks are still cached
    }

    [Fact]
    public void PublishedBlocks_AreNeverRewritten_ByATruncation()
    {
        var kv = new KvBlockCache(1, 4, 8, 8);
        kv.Grow(0, 8);
        kv.Publish(0, 0, [1, 2]);
        Assert.Equal(4, kv.Truncate(0, 6));   // cutting into the published second block drops it
    }

    [Fact]
    public async Task RecurrentModel_AttachesBlocksWithStateSnapshots()
    {
        // A model with recurrent state: the first prompt leaves blocks and branch snapshots inside its prompt (#1266) but none at the
        // shared prefix (64 tokens); the second prompt restores the branch snapshot closest before it (at 56: snapshotting the shared
        // prefix 8 rows later does not pay for its pass), and so does the third, which computes only the rest.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 4);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        var first = await e.Submit(Req(System + "first prompt"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(System + "second one"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var third = await e.Submit(Req(System + "third"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", third.Text);
        Assert.Equal("0123", second.Text);
        Assert.Equal(0, first.Usage.CachedTokens);
        Assert.Equal(56, second.Usage.CachedTokens);
        Assert.Equal(56, third.Usage.CachedTokens);
        Assert.True(d.SnapshotRestores >= 1);
        Assert.True(e.GetMetrics().StateSnapshots >= 1);
    }

    [Fact]
    public async Task RecurrentModel_ContinuesAConversation_FromThePromptEndSnapshot()
    {
        // Turn two resends turn one (prompt + reply) plus a new message; after another prompt took the slot, turn two restores the
        // snapshot taken at the end of turn one's prompt.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 4);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string turn1 = new('u', 47);
        var r1 = await e.Submit(Req(turn1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        await e.Submit(Req(new string('z', 30)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r2 = await e.Submit(Req(turn1 + "\u0001" + r1.Text + "next question"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", r2.Text);
        Assert.True(r2.Usage.CachedTokens >= 40, $"cached {r2.Usage.CachedTokens}");   // the snapshot one block before turn one's end
    }

    [Fact]
    public async Task RecurrentModel_SkipsSnapshotsThatCostAPass_WhenRecomputingIsCheaper()
    {
        // Where a pass costs more than recomputing the prompt, turn one runs in one pass (no cut at its end for a snapshot), and so
        // does a prompt sharing a short prefix with an idle context.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 4);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CheapRows() });
        string turn1 = new('u', 47);
        await e.Submit(Req(turn1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        await e.Submit(Req(new string('u', 20) + "other"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var promptChunks = d.Steps.Count(s => s.Any(x => x.Rows > 1));
        Assert.Equal(2, promptChunks);
        Assert.Equal(0, e.GetMetrics().StateSnapshots);
    }

    [Fact]
    public async Task RecurrentModel_ChunkEndSnapshots_ServeTheSecondPromptAlready()
    {
        // Prefill in chunks of 16 rows keeps the state at every chunk end (no extra pass): the second prompt, sharing 22 tokens with
        // the first, restores the one at 16.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 8);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, StepCost = CostlyRows() });
        string shared = new('s', 22);
        await e.Submit(Req(shared + new string('a', 40)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(shared + new string('b', 40)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", second.Text);
        Assert.Equal(16, second.Usage.CachedTokens);
    }

    [Fact]
    public async Task RecurrentModel_InsideStepSnapshots_CostNoPass()
    {
        // Where a pass costs more than recomputing, a decoder that keeps the state inside a step still snapshots turn one's prompt end
        // (one block before its last full block) without cutting the chunk: one pass per prompt, and turn two restores the snapshot.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 4) { InsideSnapshots = true };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CheapRows() });
        string turn1 = new('u', 47);
        var r1 = await e.Submit(Req(turn1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(1, d.Steps.Count(s => s.Any(x => x.Rows > 1)));
        Assert.Equal(1, d.InsideSnapshotsKept);
        await e.Submit(Req(new string('z', 30)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r2 = await e.Submit(Req(turn1 + "\u0001" + r1.Text + "next question"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", r2.Text);
        Assert.True(r2.Usage.CachedTokens >= 40, $"cached {r2.Usage.CachedTokens}");
        Assert.Equal(3, d.Steps.Count(s => s.Any(x => x.Rows > 1)));
    }

    [Fact]
    public async Task RecurrentModel_FirstPromptBranchingInsideAnEarlierOne_RestoresABranchSnapshot()
    {
        // A = 72 tokens of system prompt plus a 24-token hint; B = the same system prompt and a different user part, so it parts from A
        // inside A's prompt (at 72 of 96 tokens). No other context shares that prefix, so only A's branch snapshots (1/2, 3/4, 7/8 of
        // the way to its prompt end) can serve B, the first prompt to branch there; the step keeps one of them inside the prompt chunk
        // and the prompt end at the cut chunk's end.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 4) { InsideSnapshots = true };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string system = new('s', 72);
        var a = await e.Submit(Req(system + new string('h', 24)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, a.Usage.CachedTokens);
        Assert.True(e.GetMetrics().StateSnapshots >= 2, $"snapshots {e.GetMetrics().StateSnapshots}");
        var b = await e.Submit(Req(system + "user part"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", b.Text);
        Assert.True(b.Usage.CachedTokens >= 44 && b.Usage.CachedTokens <= 72, $"cached {b.Usage.CachedTokens}");
        Assert.True(d.SnapshotRestores >= 1);
    }

    [Fact]
    public async Task RecurrentModel_BranchSnapshots_NeverPushOutWantedOnes()
    {
        // Two snapshot rows: turn one leaves a branch snapshot (speculative) and its prompt-end snapshot (wanted); another prompt's
        // prompt-end snapshot then replaces the branch snapshot, not turn one's prompt end, so turn two still continues from there.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 2) { InsideSnapshots = true };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string turn1 = new('u', 95);
        var r1 = await e.Submit(Req(turn1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.True(e.GetMetrics().StateSnapshots >= 2, $"snapshots {e.GetMetrics().StateSnapshots}");
        await e.Submit(Req(new string('z', 30)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r2 = await e.Submit(Req(turn1 + "\u0001" + r1.Text + "next question"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", r2.Text);
        Assert.Equal(88, r2.Usage.CachedTokens);   // one block before turn one's last full block
    }

    [Fact]
    public async Task RecurrentModel_BranchSnapshots_DoNotCutChunksWhenNoRowWouldTakeThem()
    {
        // #1284: one snapshot row, held by the first prompt's prompt-end snapshot (wanted). A second prompt sharing nothing would only get
        // a branch snapshot by replacing a speculative one, and there is none: its chunk is not cut at the prompt end for a branch
        // snapshot that gets no row (one more pass, the serving TTFT doubled), and the step keeps its own prompt end inside it.
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128, stateSnapshots: 1) { InsideSnapshots = true };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        await e.Submit(Req(new string('u', 59)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int before = d.Steps.Count(s => s.Any(x => x.Rows > 1));
        await e.Submit(Req(new string('v', 59)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(1, d.Steps.Count(s => s.Any(x => x.Rows > 1)) - before);
    }

    [Fact]
    public async Task RecurrentModel_WithoutSnapshots_SharesNothing()
    {
        var d = new FakeBatchDecoder(1, canTruncate: false, kvBlockSize: 4, kvBlocks: 128);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var r = await e.Submit(Req(System + "C"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, r.Usage.CachedTokens);
        Assert.Equal(0, d.SnapshotRestores);
    }
}
