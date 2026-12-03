using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Window-sized KV caches (<see cref="KvWindowBlocks"/>, the caches of sliding-window layers): only the blocks a slot's window reaches
/// are held, yet prefix caching, forks, preemption, truncation by speculative decoding and slot reuse keep working. Every step of the
/// <see cref="FakeBatchDecoder"/> checks, through the window block table, that each query's window rows hold the tokens of its context.
/// </summary>
public sealed class WindowKvCacheTests
{
    private const int Window = 6;
    private const int BlockSize = 4;

    private static GenerationRequest Req(string prompt, int max = 10) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    private static StepCostModel CostlyRows() => new(fixedMs: 1, perRowMs: 1, copyMs: 0, frozen: true);

    [Fact]
    public async Task LongSequences_HoldOnlyTheirWindow()
    {
        var d = new FakeBatchDecoder(4, kvBlockSize: BlockSize, kvBlocks: 256, maxBatchTokens: 32, kvWindow: Window);
        d.Script("0123456789abcdefghijklmnopqrstuvwxyz", loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16 });
        var hs = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('a' + i), 90), max: 120))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(120, r.Usage.CompletionTokens));
        Assert.True(d.WindowKeysChecked > 4 * 200 * Window / 2, $"only {d.WindowKeysChecked} window keys checked");
        // 4 slots of ~210 tokens hold ~53 blocks each in the main pool; the window pool never held more than window + margin + a step.
        Assert.True(d.PeakWindowBlocksHeld <= 4 * 6 + 32 / BlockSize, $"window blocks held: {d.PeakWindowBlocksHeld}");
    }

    [Fact]
    public async Task ManySequences_ShareASmallPool()
    {
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 12, kvWindow: Window);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req("p" + i))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123456789", r.Text));
        Assert.True(d.WindowKeysChecked > 0);
    }

    [Fact]
    public async Task CachedPrefix_BringsItsWindowBlocks()
    {
        // As PrefixCacheTests.CachedBlocks_OutliveTheSlotThatComputedThem: the third prompt attaches the 64-token prefix, so the window
        // blocks at its end must have stayed cached when they left the first sequence's window.
        var d = new FakeBatchDecoder(1, kvBlockSize: BlockSize, kvBlocks: 64, kvWindow: Window);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string system = new('s', 64);
        await e.Submit(Req(system + "A", max: 4), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var other = await e.Submit(Req(new string('x', 40), max: 4), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var again = await e.Submit(Req(system + "B", max: 4), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, other.Usage.CachedTokens);
        Assert.Equal(64, again.Usage.CachedTokens);
        Assert.Equal("0123", again.Text);
    }

    [Fact]
    public async Task ConversationTurns_ReuseTheirSlot()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: BlockSize, kvBlocks: 128, kvWindow: Window);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string turn = new string('u', 30);
        var first = await e.Submit(Req(turn), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(turn + first.Text + "next"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123456789", second.Text);
        Assert.True(second.Usage.CachedTokens >= 28, $"cached {second.Usage.CachedTokens}");
    }

    [Fact]
    public async Task ConcurrentPrompts_AttachAPrefixAnotherPromptComputes()
    {
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 256, maxBatchTokens: 64, kvWindow: Window);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, StepCost = CostlyRows() });
        string prefix = new('s', 128);
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req(prefix + (char)('a' + i), max: 4))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123", r.Text));
        Assert.True(rs.Count(r => r.Usage.CachedTokens >= 128) >= 6, string.Join(",", rs.Select(r => r.Usage.CachedTokens)));
    }

    [Fact]
    public async Task SamplesOfOnePrompt_ForkTheirWindow()
    {
        var d = new FakeBatchDecoder(4, kvBlockSize: BlockSize, kvBlocks: 128, kvWindow: Window);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string prompt = new('p', 41);
        // The samples arrive in one admission pass (#760): admitted one by one, the first could finish its prompt before the others are
        // submitted, and they would attach its cached prefix instead of forking.
        e.PauseAdmission();
        var hs = Enumerable.Range(0, 4).Select(_ => e.Submit(Req(prompt))).ToList();
        e.ResumeAdmission();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123456789", r.Text));
        Assert.Equal(3, d.Forks);
    }

    [Fact]
    public async Task PreemptedSequences_Recompute()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: BlockSize, kvBlocks: 9, kvWindow: Window);
        d.Script("0123456789abcdefghij");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var a = e.Submit(Req("pa", max: 20), TestContext.Current.CancellationToken);
        var b = e.Submit(Req("pb", max: 20), TestContext.Current.CancellationToken);
        var rs = await Task.WhenAll(a.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken), b.CompleteAsync(cancellationToken: TestContext.Current.CancellationToken));
        Assert.All(rs, r => Assert.Equal("0123456789abcdefghij", r.Text));
        Assert.True(e.GetMetrics().Preemptions >= 1);
    }

    [Theory]
    [InlineData(8)]
    [InlineData(0)]
    public async Task SpeculativeDrafts_AreRolledBackInsideTheMargin(int margin)
    {
        // Drafts that are often wrong: every verification truncates the slot by the rejected rows of the step just run, whose window
        // blocks are only trimmed at the next step, so even a margin of 0 keeps them (a target decoder without drafts has 0, #247).
        var d = new FakeBatchDecoder(4, maxLogitsRows: 32, kvBlockSize: BlockSize, kvBlocks: 256, kvWindow: Window, windowMargin: margin);
        d.Script("0123456789abcdefghijklmnopqrstuvwxyz", loop: true);
        var spec = new GreedyGuessSpeculator(3, c => (c[^1] % 3 == 0) ? c[^1] + 1 : c[^1] + 2);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { Speculator = spec });
        var hs = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('a' + i), 20), max: 60))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(60, r.Usage.CompletionTokens));
        Assert.All(rs, r => Assert.StartsWith("0123456789abcdefghijklmnopqrstuvwxyz0123", r.Text));
        Assert.Contains(d.Truncations, t => t.Length > 0);
    }

    [Fact]
    public async Task ConversationTurns_ReuseTheirSlot_WithoutAMargin()
    {
        var d = new FakeBatchDecoder(2, kvBlockSize: BlockSize, kvBlocks: 128, kvWindow: Window, windowMargin: 0);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string turn = new string('u', 30);
        var first = await e.Submit(Req(turn), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(turn + first.Text + "next"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        // A prompt that leaves the context before the held window starts the slot over and attaches the cached blocks.
        var third = await e.Submit(Req(turn + first.Text[..3] + "other"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123456789", second.Text);
        Assert.Equal("0123456789", third.Text);
        Assert.True(second.Usage.CachedTokens >= 28, $"cached {second.Usage.CachedTokens}");
        Assert.True(third.Usage.CachedTokens >= 28, $"cached {third.Usage.CachedTokens}");
    }

    private const string Loop = "0123456789abcdefghijklmnopqrstuvwxyz";

    /// <summary>The first <paramref name="n"/> tokens of the looping <see cref="Loop"/> script.</summary>
    private static string Looped(int n) => string.Concat(Enumerable.Repeat(Loop, n / Loop.Length + 1))[..n];

    /// <summary>A window pool sized for <paramref name="windowSlots"/> slots' windows (margin 8) and one step of <paramref name="batchTokens"/> rows.</summary>
    private static int PoolFor(int windowSlots, int batchTokens = 64, int margin = 8)
        => KvWindowBlocks.PoolBlocks(windowSlots, BlockSize, Window, margin, batchTokens);

    [Theory]
    [InlineData(1, KvAdmissionPolicy.Queue)]
    [InlineData(2, KvAdmissionPolicy.Queue)]
    [InlineData(3, KvAdmissionPolicy.Queue)]
    [InlineData(1, KvAdmissionPolicy.Preempt)]
    [InlineData(3, KvAdmissionPolicy.Preempt)]
    public async Task ManyLongSequences_KeepWithinAWindowPoolBelowTheWorstCase(int windowSlots, KvAdmissionPolicy admission)
    {
        // 8 slots, but the window pool holds only windowSlots full windows: admission, chunked prefill, decode growth and preemption
        // keep every step within the free window blocks (the fake fails a step that needs more), and every token is the script's.
        int pool = PoolFor(windowSlots, 32);
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 32, kvWindow: Window, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, KvAdmission = admission });
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req(new string((char)('a' + i), 60 + 7 * i), max: 80))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(Looped(80), r.Text));
        Assert.Equal(pool, d.KvWindowBlocksTotal);
        Assert.True(d.PeakWindowBlocksHeld <= pool, $"window blocks held: {d.PeakWindowBlocksHeld} of {pool}");
        Assert.True(d.WindowKeysChecked > 8 * 120 * Window / 2, $"only {d.WindowKeysChecked} window keys checked");
    }

    [Theory]
    [InlineData(KvAdmissionPolicy.Queue)]
    [InlineData(KvAdmissionPolicy.Preempt)]
    public async Task ShortPromptsThatOutgrowTheWindow_AreNotAdmittedOnlyToBePreempted(KvAdmissionPolicy admission)
    {
        // #381 (Gemma 4 31B, 8 slots, window pool of 2 windows): prompts shorter than a window that generate past it were admitted by
        // their prompt blocks, then preempted over and over as they grew. Admission counts the window blocks they hold at MaxTokens.
        int pool = PoolFor(2, 32);
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 32, kvWindow: Window, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { KvAdmission = admission, StepCost = CostlyRows() });
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req("p" + (char)('a' + i), max: 40))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(Looped(40), r.Text));
        Assert.Equal(0, e.GetMetrics().Preemptions);
        Assert.Contains(d.Steps, step => step.Length > 1);
        Assert.True(d.PeakWindowBlocksHeld <= pool, $"window blocks held: {d.PeakWindowBlocksHeld} of {pool}");
    }

    [Fact]
    public async Task ShortSequences_RunTogetherInAWindowPoolOfOneWindow()
    {
        // Sequences shorter than a window take only the blocks they fill: a pool of one window plus a step still runs several at once.
        int pool = PoolFor(1, 32) + 8;
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 32, kvWindow: Window, windowPoolBlocks: pool);
        d.Script("0");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req("p" + i, max: 2))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0", r.Text));
        Assert.Contains(d.Steps, step => step.Length > 1);
    }

    [Fact]
    public async Task IdleSlots_GiveBackTheirWindowBlocks()
    {
        // Finished conversations keep their slots' window blocks cached until a running sequence needs them.
        int pool = PoolFor(1, 32);
        var d = new FakeBatchDecoder(4, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 32, kvWindow: Window, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16 });
        for (int i = 0; i < 4; i++)
        {
            var r = await e.Submit(Req(new string((char)('a' + i), 50), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Equal(Looped(40), r.Text);
        }

        var last = await e.Submit(Req(new string('a', 50), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(Looped(40), last.Text);
        Assert.True(d.PeakWindowBlocksHeld <= pool);
    }

    [Fact]
    public async Task SamplesOfOnePrompt_ForkWithinASmallWindowPool()
    {
        int pool = PoolFor(2);
        var d = new FakeBatchDecoder(4, kvBlockSize: BlockSize, kvBlocks: 256, kvWindow: Window, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { StepCost = CostlyRows() });
        string prompt = new('p', 41);
        // The samples arrive in one admission pass (#760): admitted one by one, the first could finish its prompt before the others are
        // submitted, and they would attach its cached prefix instead of forking.
        e.PauseAdmission();
        var hs = Enumerable.Range(0, 4).Select(_ => e.Submit(Req(prompt, max: 50))).ToList();
        e.ResumeAdmission();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(Looped(50), r.Text));
        Assert.True(d.Forks >= 1);
        Assert.True(d.PeakWindowBlocksHeld <= pool);
    }

    [Theory]
    [InlineData(8)]
    [InlineData(0)]
    public async Task SpeculativeDrafts_KeepWithinASmallWindowPool(int margin)
    {
        int pool = PoolFor(2, 64, margin);
        var d = new FakeBatchDecoder(4, maxLogitsRows: 32, kvBlockSize: BlockSize, kvBlocks: 256, kvWindow: Window, windowMargin: margin, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        var spec = new GreedyGuessSpeculator(3, c => (c[^1] % 3 == 0) ? c[^1] + 1 : c[^1] + 2);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { Speculator = spec });
        var hs = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('a' + i), 20 + 9 * i), max: 60))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal(Looped(60), r.Text));
        Assert.Contains(d.Truncations, t => t.Length > 0);
        Assert.True(d.PeakWindowBlocksHeld <= pool);
    }

    [Fact]
    public async Task SharedPrefixes_AttachWithinASmallWindowPool()
    {
        int pool = PoolFor(2);
        var d = new FakeBatchDecoder(8, kvBlockSize: BlockSize, kvBlocks: 256, maxBatchTokens: 64, kvWindow: Window, windowPoolBlocks: pool);
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16, StepCost = CostlyRows() });
        string prefix = new('s', 128);
        var hs = Enumerable.Range(0, 8).Select(i => e.Submit(Req(prefix + (char)('a' + i), max: 4))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123", r.Text));
        Assert.Contains(rs, r => r.Usage.CachedTokens >= 128);
    }

    [Fact]
    public async Task MainPoolShort_PreemptedSequencesRecomputeWithinAWindowPool()
    {
        // Admission keeps the window pool from running short by decode growth (it counts each sequence's window blocks at MaxTokens, #381),
        // so the main pool runs short here: the preempted sequences recompute their context within the window pool too.
        int pool = PoolFor(2, 16);
        var d = new FakeBatchDecoder(3, kvBlockSize: BlockSize, kvBlocks: 10, maxBatchTokens: 16, kvWindow: Window, windowPoolBlocks: pool);
        d.Script("0123456789abcdefghij");
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { KvAdmission = KvAdmissionPolicy.Preempt });
        var hs = Enumerable.Range(0, 3).Select(i => e.Submit(Req("p" + i, max: 20))).ToList();
        var rs = await Task.WhenAll(hs.Select(h => h.CompleteAsync()));
        Assert.All(rs, r => Assert.Equal("0123456789abcdefghij", r.Text));
        Assert.True(e.GetMetrics().Preemptions >= 1);
        Assert.True(d.PeakWindowBlocksHeld <= pool, $"window blocks held: {d.PeakWindowBlocksHeld} of {pool}");
    }

    [Fact]
    public async Task OneSlot_SharedPrefix_StaysAttachableAfterLongReplies()
    {
        // #714 (Gemma 4, --slots 1): requests sharing a system prompt longer than the window, each with a user part and reply far longer than
        // the window. The window blocks at the end of the shared prefix leave the slot's window early and plain LRU evicts them before the
        // next request; the engine keeps the window blocks of a prefix it saw shared (and of prompt ends) cached longest.
        int pool = PoolFor(1, 64, margin: 0);
        var d = new FakeBatchDecoder(1, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 64, kvWindow: Window, windowMargin: 0, windowPoolBlocks: pool);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = 16 });
        string system = new('s', 64);
        var first = await e.Submit(Req(system + new string('a', 40), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var second = await e.Submit(Req(system + new string('b', 40), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var third = await e.Submit(Req(system + new string('c', 40), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        var repeat = await e.Submit(Req(system + new string('c', 40), max: 40), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.All(new[] { first, second, third, repeat }, r => Assert.Equal(Looped(40), r.Text));
        Assert.Equal(pool, d.KvWindowBlocksTotal);
        Assert.True(d.PeakWindowBlocksHeld <= pool, $"window blocks held: {d.PeakWindowBlocksHeld} of {pool}");
        // The second request learns that the system prompt is shared (the slot's context had it); from the third on it is attached.
        Assert.True(third.Usage.CachedTokens >= 64, $"third: cached {third.Usage.CachedTokens}");
        // The same prompt again attaches up to its end (its last two full blocks are kept).
        Assert.True(repeat.Usage.CachedTokens >= 64 + 40 - 2 * BlockSize, $"repeat: cached {repeat.Usage.CachedTokens}");
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OneSlot_SharedPrefix_StaysAttachableAfterRepliesBeyondTheSpareStepRows(bool keptWindow)
    {
        // #745 (Gemma 4 on Metal, --slots 1: 1024-key window, 512 rows per step): a pool of one live window and one step's rows has only
        // those rows to spare. Once a reply longer than the window plus the spare rows has moved the live window past the shared prefix's
        // end, the kept blocks of that end (about a window of them) are evicted during every reply, and no request attaches the prefix. The
        // one-slot pool reserves a kept window (KvWindowBlocks.KeptWindowsFor). Here: a 32-key window (11 blocks per slot) against 8 rows
        // per step (2 blocks), replies of 80 tokens.
        const int window = 32, rows = 8;
        int live = KvWindowBlocks.PoolBlocks(1, BlockSize, window, 0, rows);
        int pool = KvWindowBlocks.PoolBlocks(1 + KvWindowBlocks.KeptWindowsFor(1), BlockSize, window, 0, rows);
        Assert.True(pool > live);
        var d = new FakeBatchDecoder(1, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: rows, kvWindow: window, windowMargin: 0,
            windowPoolBlocks: keptWindow ? 0 : live);
        Assert.Equal(keptWindow ? pool : live, d.KvWindowBlocksTotal);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = rows });
        string system = new('s', 64);
        var rs = new List<GenerationResult>();
        foreach (char c in "abcabc")
        {
            rs.Add(await e.Submit(Req(system + new string(c, 20), max: 80), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken));
        }

        Assert.All(rs, r => Assert.Equal(Looped(80), r.Text));
        Assert.True(d.PeakWindowBlocksHeld <= d.KvWindowBlocksTotal);
        if (!keptWindow)
        {
            // The cause: without the kept window no request after a long reply attaches the shared prefix.
            Assert.All(rs, r => Assert.True(r.Usage.CachedTokens < 64, $"cached {r.Usage.CachedTokens}"));
            return;
        }

        // The second request learns that the system prompt is shared; from the third on it is attached, the second round included.
        Assert.All(rs.Skip(2), r => Assert.True(r.Usage.CachedTokens >= 64, $"cached {r.Usage.CachedTokens}"));
    }

    [Fact]
    public async Task OneSlot_SharedPrefix_ReusedWhileTheWindowIsHeld()
    {
        // The repro of #714 with short replies: the slot itself still holds the window at the end of the shared prefix, so every later
        // request reuses it by truncation.
        var d = new FakeBatchDecoder(1, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: 64, kvWindow: Window, windowMargin: 0,
            windowPoolBlocks: PoolFor(1, 64, margin: 0));
        d.Script("0");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string system = new('s', 64);
        var rs = new List<GenerationResult>();
        foreach (char c in "abcabc")
        {
            rs.Add(await e.Submit(Req(system + c, max: 1), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken));
        }

        Assert.All(rs, r => Assert.Equal("0", r.Text));
        Assert.All(rs.Skip(1), r => Assert.True(r.Usage.CachedTokens >= 64, $"cached {r.Usage.CachedTokens}"));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task BranchInsideThePrompt_AfterAReplyBeyondTheWindow_ReusesTheSharedPrefix(bool earlierRequest)
    {
        // #1259 (Gemma 4 12B on Metal, one slot): request A (a system prompt with a schema hint appended, then a user part) gets a reply longer
        // than the window; request B is the same request without the hint, so it branches inside A's prompt, before the prompt end whose
        // window blocks were kept. The window blocks at the branch point had left the slot's window during A and were plain cached blocks,
        // evicted before the kept windows of earlier requests: B found 0 cached tokens and recomputed the whole prompt. The window blocks of
        // a running prompt now rank above those of earlier requests. One-slot pool: 2 windows of 32 keys + one step of 32 rows (30 blocks).
        const int window = 32, rows = 32;
        var d = new FakeBatchDecoder(1, kvBlockSize: BlockSize, kvBlocks: 512, maxBatchTokens: rows, kvWindow: window, windowMargin: 0);
        d.Script(Loop, loop: true);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { PrefillChunk = rows });
        var ct = TestContext.Current.CancellationToken;
        if (earlierRequest)
        {
            // Another conversation before: its prompt end's window stays kept.
            await e.Submit(Req(new string('x', 100), max: 40), ct).CompleteAsync(ct);
        }

        string system = new('s', 72), hint = new('h', 12), user = new('u', 16);
        var a = await e.Submit(Req(system + hint + user, max: 50), ct).CompleteAsync(ct);
        var b = await e.Submit(Req(system + user, max: 8), ct).CompleteAsync(ct);
        Assert.Equal(Looped(50), a.Text);
        Assert.Equal(Looped(8), b.Text);
        Assert.True(d.PeakWindowBlocksHeld <= d.KvWindowBlocksTotal);
        Assert.True(b.Usage.CachedTokens >= system.Length - BlockSize, $"B: cached {b.Usage.CachedTokens}");
    }

    [Fact]
    public void KeptBlocks_AreEvictedAfterOtherCachedBlocks()
    {
        var pool = new KvBlockPool(4);
        int[] b = [pool.Allocate(), pool.Allocate(), pool.Allocate(), pool.Allocate()];
        for (int i = 0; i < 4; i++)
        {
            pool.Publish(b[i], (UInt128)(100 + i));
        }

        pool.Keep(b[0]);
        foreach (int x in b)
        {
            pool.Release(x);                       // b0 released first, but kept
        }

        pool.Keep(b[1]);                           // marked while free: moves behind the unmarked ones
        Assert.Equal(4, pool.Cached);
        Assert.Equal(b[2], pool.Allocate());
        Assert.Equal(b[3], pool.Allocate());
        Assert.Equal(b[0], pool.Allocate());       // kept ones last, least recently released first
        Assert.True(pool.TryFind(101, out int found) && found == b[1] && pool.IsKept(b[1]));
        pool.Retain(b[1]);
        pool.Release(b[1]);
        Assert.Equal(b[1], pool.Allocate());
        Assert.False(pool.IsKept(b[1]));           // its content (and mark) went with the eviction
    }

    [Fact]
    public void FirmlyKeptBlocks_OutlastPlainlyKeptOnes_UntilLoosened()
    {
        // #1259: plain marks (the window blocks of a prompt) rank between unmarked blocks and firm ones (prompt ends, shared prefixes);
        // Loosen turns the firm marks of free blocks into plain ones behind the plainly kept blocks that are free now.
        var pool = new KvBlockPool(5);
        int[] b = [.. Enumerable.Range(0, 5).Select(_ => pool.Allocate())];
        for (int i = 0; i < 5; i++)
        {
            pool.Publish(b[i], (UInt128)(200 + i));
        }

        pool.Keep(b[0], firm: true);
        pool.Keep(b[1], firm: false);
        pool.Keep(b[2], firm: false);
        pool.Keep(b[2], firm: true);              // raised to firm
        pool.Keep(b[0], firm: false);             // a mark never weakens by Keep
        foreach (int x in b)
        {
            pool.Release(x);
        }

        Assert.True(pool.IsKeptFirmly(b[0]) && pool.IsKeptFirmly(b[2]) && !pool.IsKeptFirmly(b[1]) && pool.IsKept(b[1]) && !pool.IsKept(b[3]));
        pool.Loosen();                            // b0, b2 now plainly kept, behind b1
        Assert.False(pool.IsKeptFirmly(b[0]) || pool.IsKeptFirmly(b[2]));
        Assert.True(pool.IsKept(b[0]) && pool.IsKept(b[2]));
        int[] order = [.. Enumerable.Range(0, 5).Select(_ => pool.Allocate())];
        Assert.Equal([b[3], b[4], b[1], b[0], b[2]], order);
        Assert.Equal(0, pool.Free);

        // Blocks held while loosening keep their firm mark and go back behind the plain ones.
        var held = new KvBlockPool(3);
        int[] h = [held.Allocate(), held.Allocate(), held.Allocate()];
        for (int i = 0; i < 3; i++)
        {
            held.Publish(h[i], (UInt128)(300 + i));
        }

        held.Keep(h[0], firm: true);
        held.Keep(h[1], firm: false);
        held.Loosen();
        held.Release(h[0]);
        held.Release(h[1]);
        held.Release(h[2]);
        Assert.Equal([h[2], h[1], h[0]], [held.Allocate(), held.Allocate(), held.Allocate()]);
    }

    [Fact]
    public void Gauges_CountTheTrimAndCopyOnWrite()
    {
        var window = new KvWindowBlocks(2, 4, 16, 16, window: 6, margin: 0, copyKv: (_, _, _) => true);
        var kv = new KvBlockCache(2, 4, 64, 16, copyKv: (_, _, _) => true, window: window);
        Assert.Equal(5, window.SlotBlocks);
        kv.Grow(0, 30);                                 // 8 window blocks
        Assert.Equal(8, kv.WindowReleasable(0));
        kv.Trim(0, 30);                                 // keeps from 30 - 6 + 1 = 25: blocks 6, 7
        Assert.Equal(14, kv.WindowFree);
        Assert.Equal(2, kv.WindowReleasable(0));
        Assert.Equal(0, kv.WindowNeeded(0, 30, 2));     // 30, 31 still fit block 7
        Assert.Equal(1, kv.WindowNeeded(0, 30, 3));
        Assert.True(kv.Fork(1, 0));                     // shares blocks 6, 7 (7 partly filled)
        Assert.Equal(0, kv.WindowReleasable(0));
        Assert.Equal(1, kv.WindowNeeded(1, 30, 1));     // copy-on-write of the shared block 7
    }

    [Fact]
    public void Truncation_BeforeTheHeldWindow_StartsOver()
    {
        var window = new KvWindowBlocks(1, 4, 16, 16, window: 6, margin: 4, copyKv: null);
        var kv = new KvBlockCache(1, 4, 16, 16, window: window);
        kv.Grow(0, 40);
        kv.Trim(0, 40);                       // keeps from position 40 - 6 + 1 - 4 = 31: blocks 7..9
        Assert.Equal(36, kv.Truncate(0, 36)); // the window of a query at 36 (31..35) is held
        Assert.Equal(0, kv.Truncate(0, 20));  // the window of a query at 20 is gone: the slot starts over
        Assert.Equal(16, window.Free);
    }

    [Fact]
    public void Find_NeedsTheWindowBlocksAtTheEndOfTheRun()
    {
        var window = new KvWindowBlocks(2, 4, 16, 16, window: 6, margin: 0, copyKv: null);
        var kv = new KvBlockCache(2, 4, 32, 16, window: window);
        kv.Grow(0, 24);
        kv.Publish(0, 0, [10, 11, 12, 13, 14, 15]);
        kv.Trim(0, 24);                                  // the window blocks 0..3 leave (published: they stay cached)
        Assert.Equal(6, kv.Find([10, 11, 12, 13, 14, 15], out _));
        kv.Release(0, 0);
        window.Grow(1, 64);                              // takes every free window block, evicting the cached ones
        Assert.Equal(0, kv.Find([10, 11, 12, 13, 14, 15], out _));
    }

    [Fact]
    public void Truncation_IntoAPublishedBlock_KeepsItAndCopiesOnWrite()
    {
        int copies = 0;
        var window = new KvWindowBlocks(1, 4, 16, 16, window: 64, margin: 0, copyKv: (_, _, n) =>
        {
            copies += n;
            return true;
        });
        var kv = new KvBlockCache(1, 4, 16, 16, copyKv: (_, _, n) =>
        {
            copies += n;
            return true;
        }, window: window);
        kv.Grow(0, 30);
        kv.Publish(0, 0, [10, 11, 12, 13, 14, 15, 16]);
        Assert.Equal(23, kv.Truncate(0, 23));           // inside the published block 5: kept (#743)
        int published = kv.Blocks(0)[5];
        Assert.False(kv.IsPrivate(0, 5));
        Assert.Equal(1, kv.Needed(0, 23, 1));           // its copy
        Assert.Equal(1, kv.WindowNeeded(0, 23, 1));
        Assert.True(kv.Unshare(0, 23));
        Assert.Equal(6, copies);                        // 3 rows of each pool
        Assert.NotEqual(published, kv.Blocks(0)[5]);
        Assert.True(kv.IsPrivate(0, 5));
        Assert.Equal(6, kv.Find([10, 11, 12, 13, 14, 15], out _));   // the published block stays cached

        // A device that cannot copy drops the block, as before.
        var plain = new KvBlockCache(1, 4, 16, 16);
        plain.Grow(0, 30);
        plain.Publish(0, 0, [10, 11, 12, 13, 14, 15, 16]);
        Assert.Equal(20, plain.Truncate(0, 23));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(64)]
    public async Task RepeatedPrompt_EndingInsideAPublishedBlock_ReusesAllButItsLastToken(int window)
    {
        // #743: a prompt of a whole number of blocks, sent again after its reply, reuses its first n - 1 tokens from the slot, not only
        // the whole blocks before them (Gemma 3 1B in the C API smoke test: 96 instead of 111 of 112).
        var d = new FakeBatchDecoder(2, kvBlockSize: BlockSize, kvBlocks: 64, kvWindow: window);
        d.Script("0123456789");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        string prompt = new('p', 31);   // 32 tokens with the marker
        var first = await e.Submit(Req(prompt), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(0, first.Usage.PromptTokens % BlockSize);
        var again = await e.Submit(Req(prompt), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(first.Text, again.Text);
        Assert.Equal(first.Usage.PromptTokens - 1, again.Usage.CachedTokens);
        var third = await e.Submit(Req(prompt), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(first.Text, third.Text);
        Assert.Equal(first.Usage.PromptTokens - 1, third.Usage.CachedTokens);
    }
}
