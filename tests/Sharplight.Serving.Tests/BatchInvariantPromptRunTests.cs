using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Batch-invariant decoders (<see cref="IBatchDecoder.MinPromptRunRows"/>, #1473): the engine never computes a prompt of at least that many
/// rows in a shorter run — not when other requests fill the step's budget (chunked prefill), and not when a slot's context or cached
/// blocks hold most of the prompt (only that many rows are left to compute at least) — so each prompt row takes the attention form it
/// takes when the prompt runs alone in one run.
/// </summary>
public sealed class BatchInvariantPromptRunTests
{
    private const int MinRun = 16;
    private static readonly string System = new('s', 64);

    private static GenerationRequest Req(string prompt, int max = 4) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    /// <summary>Rows of every step input that computes prompt rows (it starts before <paramref name="promptLength"/>).</summary>
    private static List<int> PromptRuns(FakeBatchDecoder d, int promptLength)
    {
        var runs = new List<int>();
        int row = 0;
        for (int i = 0; i < d.Steps.Count; i++)
        {
            foreach (var (_, rows, _) in d.Steps[i])
            {
                if (d.Rows[row].Position < promptLength)
                {
                    runs.Add(rows);
                }

                row += rows;
            }
        }

        return runs;
    }

    [Theory]
    [InlineData(MinRun)]
    [InlineData(0)]
    public async Task ChunkedPrefill_NeverCutsAPromptIntoAShortRun(int minRun)
    {
        // A decodes while B's 41-row prompt needs two steps of 32 rows: the plain engine cuts it into a full chunk and a short rest.
        var d = new FakeBatchDecoder(2, maxBatchTokens: 32) { MinPromptRunRows = minRun };
        d.Script(new string('r', 12));
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var a = e.Submit(Req("a", max: 12), TestContext.Current.CancellationToken);
        var b = e.Submit(Req(new string('b', 40), max: 12), TestContext.Current.CancellationToken);
        var ra = await a.CompleteAsync(TestContext.Current.CancellationToken);
        var rb = await b.CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(new string('r', 12), ra.Text);
        Assert.Equal(new string('r', 12), rb.Text);
        var bRuns = PromptRuns(d, 41).Where(rows => rows > 2).ToList();
        Assert.Equal(41, bRuns.Sum());
        if (minRun > 0)
        {
            Assert.All(bRuns, rows => Assert.True(rows >= MinRun, $"prompt runs {string.Join(",", bRuns)}"));
        }
        else
        {
            Assert.Contains(bRuns, rows => rows < MinRun);
        }
    }

    [Theory]
    [InlineData(MinRun)]
    [InlineData(0)]
    public async Task CachedBlocks_LeaveAWholeRunToCompute(int minRun)
    {
        var d = new FakeBatchDecoder(1, kvBlockSize: 4, kvBlocks: 64) { MinPromptRunRows = minRun };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var first = await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        // Another prompt takes the one slot: the next one attaches the first prompt's cached blocks instead of continuing the slot.
        await e.Submit(Req(new string('x', 40)), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int steps = d.Steps.Count;
        var again = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", first.Text);
        Assert.Equal("0123", again.Text);
        // The 66-row prompts' runs (without the other prompt's 41-row run and its decode rows at positions below 66): the 64-row budget
        // leaves a 2-row rest, so the batch-invariant engine runs 50 + 16 rows; the cached prompt recomputes 18 rows from block 12 instead
        // of 2 from block 16.
        var runs = PromptRuns(d, 66).Where(rows => rows > 1 && rows != 41).ToList();
        Assert.Equal(minRun > 0 ? [50, 16, 18] : [64, 2, 2], runs);
        Assert.Equal(minRun > 0 ? 48 : 64, again.Usage.CachedTokens);
        Assert.True(d.Steps.Count > steps);
    }

    [Theory]
    [InlineData(MinRun)]
    [InlineData(0)]
    public async Task SlotContextReuse_LeavesAWholeRunToCompute(int minRun)
    {
        // Not paged: the next prompt continues the slot's own context (prefix reuse), at most to a whole run before its end.
        var d = new FakeBatchDecoder(1, maxBatchTokens: 128) { MinPromptRunRows = minRun };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int steps = d.Steps.Count;
        var again = await e.Submit(Req(System + "B"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", again.Text);
        var promptRun = d.Steps[steps].Single().Rows;
        Assert.Equal(minRun > 0 ? MinRun : 2, promptRun);
    }

    [Fact]
    public async Task ShortPrompts_KeepTheirReuse()
    {
        // A prompt shorter than a run runs on the short-run attention form however it is cut: reuse stays as without the rule.
        var d = new FakeBatchDecoder(1, maxBatchTokens: 128) { MinPromptRunRows = MinRun };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req("abcdefghA"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int steps = d.Steps.Count;
        var again = await e.Submit(Req("abcdefghB"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", again.Text);
        Assert.Equal(2, d.Steps[steps].Single().Rows);
    }

    [Theory]
    [InlineData(MinRun)]
    [InlineData(0)]
    public async Task ShortPrompts_DoNotReuseALongPromptsFlashRows(int minRun)
    {
        // A short prompt computes every row on split-K decoding alone; the long prompt's rows (flash attention) do not serve it.
        var d = new FakeBatchDecoder(1, maxBatchTokens: 128) { MinPromptRunRows = minRun };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int steps = d.Steps.Count;
        var again = await e.Submit(Req("ssssssssB"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", again.Text);
        Assert.Equal(minRun > 0 ? 10 : 2, d.Steps[steps].Single().Rows);
    }

    [Theory]
    [InlineData(MinRun, false)]
    [InlineData(0, false)]
    [InlineData(MinRun, true)]
    [InlineData(0, true)]
    public async Task LongPrompts_DoNotReuseDecodeRows(int minRun, bool paged)
    {
        // The next turn of a conversation: the earlier answer's rows were decoded (split-K) but run on flash attention in the new prompt
        // alone, so only the earlier prompt's rows are reused (66 of the 69 rows in the slot: the last answer token was never fed).
        var d = paged ? new FakeBatchDecoder(1, maxBatchTokens: 128, kvBlockSize: 4, kvBlocks: 128) { MinPromptRunRows = minRun }
            : new FakeBatchDecoder(1, maxBatchTokens: 128) { MinPromptRunRows = minRun };
        d.Script("0123");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        await e.Submit(Req(System + "A"), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        int steps = d.Steps.Count;
        int[] next = [.. T.Prompt(System + "A"), .. "0123"u8.ToArray().Select(b => (int)b), .. T.Prompt(new string('q', 20))];
        var again = await e.Submit(new GenerationRequest { PromptTokens = next, MaxTokens = 4, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal("0123", again.Text);
        Assert.Equal(91, next.Length);
        Assert.Equal(minRun > 0 ? 91 - 66 : 91 - 69, d.Steps[steps].Single().Rows);
    }

    /// <summary>Every step input: its first position, rows and whether it has a logits row.</summary>
    private static List<(int Start, int Rows, bool Logits)> Runs(FakeBatchDecoder d)
    {
        var runs = new List<(int, int, bool)>();
        int row = 0;
        for (int i = 0; i < d.Steps.Count; i++)
        {
            foreach (var (_, rows, logits) in d.Steps[i])
            {
                runs.Add((d.Rows[row].Position, rows, logits));
                row += rows;
            }
        }

        return runs;
    }

    [Theory]
    [InlineData(MinRun, 4, false)]
    [InlineData(0, 4, false)]
    [InlineData(MinRun, 0, false)]
    [InlineData(0, 0, false)]
    [InlineData(MinRun, 4, true)]
    [InlineData(0, 4, true)]
    public async Task Replay_KeepsEachRowsAttentionForm(int minRun, int promptMargin, bool samePrompt)
    {
        // #1530: two 41-row prompts that each grow by 40 decoded tokens in a pool of 32 blocks of 4: the newer sequence is preempted and
        // replays its context (prompt and decoded tokens). The prompt's rows took flash attention in runs of at least 16 rows, the decoded
        // tokens split-K decoding (1-row runs): the replay feeds the prompt rows in whole runs that end at the prompt's end and the decoded
        // rows in runs shorter than 16 rows. The plain engine replays in chunks of up to 64 rows across the prompt's end. Prompts that
        // differ only in their last row share cached blocks: the replay attaches them only up to a whole run before the prompt's end.
        int promptLength = 41 + promptMargin;
        var d = new FakeBatchDecoder(2, kvBlockSize: 4, kvBlocks: samePrompt ? 26 : 32 + promptMargin / 2) { MinPromptRunRows = minRun };
        string reply = new('r', 40);
        d.Script(reply);
        using var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { KvAdmission = KvAdmissionPolicy.Preempt });
        var a = e.Submit(Req(new string('a', promptLength - 1), max: 40), TestContext.Current.CancellationToken);
        var b = e.Submit(Req(samePrompt ? new string('a', promptLength - 2) + "b" : new string('b', promptLength - 1), max: 40), TestContext.Current.CancellationToken);
        var ra = await a.CompleteAsync(TestContext.Current.CancellationToken);
        var rb = await b.CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Equal(reply, ra.Text);
        Assert.Equal(reply, rb.Text);
        Assert.True(e.GetMetrics().Preemptions >= 1, "expected a preemption");
        var runs = Runs(d);
        string shown = string.Join(" ", runs.Select(r => $"{r.Start}+{r.Rows}{(r.Logits ? "L" : "")}"));
        // Replayed decoded rows: several rows without logits from the prompt's end on.
        Assert.Contains(runs, r => r.Start >= promptLength && r.Rows > 1 && !r.Logits);
        bool keepsForms = runs.All(r => r.Start < promptLength ? r.Rows >= MinRun && r.Start + r.Rows <= promptLength : r.Rows < MinRun);
        Assert.True(keepsForms == minRun > 0, shown);
        if (samePrompt)
        {
            // The other sequence holds the cached blocks of the first 40 prompt rows: the plain replay attaches them and computes the
            // prompt's last 5 rows together with decoded ones, the batch-invariant replay attaches 7 blocks and computes 17 prompt rows.
            Assert.Contains(runs, r => !r.Logits && (minRun > 0 ? r.Start == 28 && r.Rows == 17 : r.Start == 40 && r.Rows > 5));
        }
    }
}
