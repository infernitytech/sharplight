using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <see cref="EngineOptions.MaxInterTokenLatency"/> (#1024, benchmarks.md §349): while some sequence decodes, a step carries no more rows than
/// the engine's step prices fit into the target. The decoder simulates its step times and the step prices are frozen, so nothing here
/// depends on the host's load or on wall-clock time (the §114.5 pattern).
/// </summary>
public class LatencyBoundStepTests
{
    /// <summary>A context (and generation length) that sequences decoding at simulated step times do not reach during a test.</summary>
    private const int LongContext = 1 << 24;

    /// <summary>Step price of the simulated device and of the frozen cost model: 2 ms plus 0.05 ms per row.</summary>
    private static double StepMs(int rows) => 2 + 0.05 * rows;

    private static GenerationRequest Req(string prompt, int max) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    private static (FakeBatchDecoder Decoder, InferenceEngine Engine) Create(TimeSpan? target, bool tiles = false, double stretch = 0,
        int granule = 32, Func<int, double>? device = null, bool tileEdges = true)
    {
        device ??= StepMs;
        var d = new FakeBatchDecoder(8, contextLength: LongContext, maxBatchTokens: 512)
        {
            StepDelayForRows = rows => TimeSpan.FromMilliseconds(device(rows)),
            SimulatesStepTime = true,
        };
        d.Script("a", loop: true);
        var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions
        {
            MinBatchTokens = 0, BatchTokensGranule = granule, TileAwarePrompts = tiles, PricedPromptChunks = false, TileEdgeSteps = tileEdges,
            StepCost = new StepCostModel(fixedMs: 2, perRowMs: 0.05, copyMs: 0, frozen: true),
            MaxInterTokenLatency = target, MaxStepStretch = stretch,
        });
        return (d, e);
    }

    [Fact]
    public void MaxInterTokenLatency_IsOffByDefault()
    {
        Assert.Null(new EngineOptions().MaxInterTokenLatency);
    }

    /// <summary>
    /// Two sequences decode while a 300-row prompt arrives. Unbounded, it rides one step of all its rows (17 ms). With an 8 ms target the
    /// prices allow 120 rows, rounded down to 96 (three 32-row tiles); with a 1 ms target (below the decode-only step) the steps still carry
    /// the decode rows and 16 prompt rows, so the prompt progresses. Every bounded step keeps the running sequences decoding. With the token-tile
    /// prices on (the server default) the bound is the same: it prices steps on <see cref="PromptRowCost"/>, not on the tile fit (#1555).
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(8)]
    [InlineData(1)]
    [InlineData(8, true)]
    public async Task PromptStepsWhileOthersDecode_StayWithinTheTarget(int targetMs, bool tiles = false)
    {
        var (d, e) = Create(targetMs > 0 ? TimeSpan.FromMilliseconds(targetMs) : null, tiles);
        using (e)
        {
            using var cts = new CancellationTokenSource();
            var running = Enumerable.Range(0, 2).Select(i => e.Submit(Req(((char)('r' + i)).ToString(), LongContext), cts.Token)).ToList();
            // The cost model counts as measured after 16 steps.
            await T.WaitUntil(() => d.Steps.Count > 20);

            string prompt = new('b', 300);
            int length = T.Prompt(prompt).Length;
            int start = d.Steps.Count;
            // A long generation: the prompt-pace floor (1 / 16 of the generation) stays below the 16-row floor.
            var prompted = e.Submit(Req(prompt, LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > start + 60));

            // Steps that carry prompt rows beside the two decoding sequences.
            var steps = d.Steps.ToList().Skip(start).Where(s => s.Count(x => x.Rows == 1) >= 2 && s.Any(x => x.Rows > 1)).ToList();
            var rows = steps.Select(s => s.Sum(x => x.Rows)).ToList();
            Assert.NotEmpty(rows);
            switch (targetMs)
            {
                case 0:
                    Assert.Contains(rows, r => r >= length);
                    break;
                case 8:
                    // The last chunk takes the short rest with it (#1685): 96, 96, 115.
                    Assert.All(rows.SkipLast(1), r => Assert.True(r <= 96, string.Join(",", rows)));
                    Assert.Contains(96, rows);
                    break;
                default:
                    Assert.All(rows, r => Assert.True(r <= 2 + 16, string.Join(",", rows)));
                    break;
            }

            cts.Cancel();
            await Task.WhenAll(running.Append(prompted).Select(h => h.CompleteAsync()));
        }
    }

    /// <summary>
    /// A target below the decode-only step (#1555: Qwen3.8-27B's decode step alone exceeds 20 ms) still lets prompts keep pace: the waiting
    /// prompt rows enter within 1 / 16 of a generation (the finished requests' mean tokens), not 16 rows per step (which starved the closed
    /// loop's prompts: 0.2-0.37x the default throughput, TTFT up to 83 s).
    /// </summary>
    [Fact]
    public async Task TargetBelowTheDecodeStep_PromptsKeepPace()
    {
        var (d, e) = Create(TimeSpan.FromMilliseconds(1));
        using (e)
        {
            // Two finished requests of 32 tokens each: prompts enter within 2 steps.
            foreach (char c in "xy")
            {
                await e.Submit(Req(c.ToString(), 32), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            }

            using var cts = new CancellationTokenSource();
            var running = Enumerable.Range(0, 2).Select(i => e.Submit(Req(((char)('r' + i)).ToString(), LongContext), cts.Token)).ToList();
            await T.WaitUntil(() => d.Steps.Count > 80);

            string prompt = new('b', 300);
            int length = T.Prompt(prompt).Length;
            int start = d.Steps.Count;
            var prompted = e.Submit(Req(prompt, LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > start + 20));
            var rows = d.Steps.ToList().Skip(start).Where(s => s.Count(x => x.Rows == 1) >= 2 && s.Any(x => x.Rows > 1)).Select(s => s.Sum(x => x.Rows)).ToList();
            // 2 decode rows + half the waiting prompt rows per step, rounded up to whole 32-row tiles.
            static int Tiles(int r) => (r + 31) / 32 * 32;
            int first = Tiles(2 + (length + 1) / 2);
            Assert.Equal(first, rows[0]);
            Assert.Equal(Tiles(2 + (length - (first - 2) + 1) / 2), rows[1]);

            cts.Cancel();
            await Task.WhenAll(running.Append(prompted).Select(h => h.CompleteAsync()));
        }
    }

    /// <summary>A prompt on an idle engine (no sequence decodes, nobody waits for a token) takes its whole step even with a tight target.</summary>
    [Fact]
    public async Task PromptOnAnIdleEngine_IsNotBounded()
    {
        var (d, e) = Create(TimeSpan.FromMilliseconds(8));
        using (e)
        {
            // Enough steps for the cost model to count as measured.
            Assert.Equal(new string('a', 24), (await e.Submit(Req("w", 24), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken)).Text);
            Assert.True(d.Steps.Count > 16);

            string prompt = new('b', 300);
            int length = T.Prompt(prompt).Length;
            int start = d.Steps.Count;
            await e.Submit(Req(prompt, 2), TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
            Assert.Equal(length, d.Steps.ToList()[start].Sum(x => x.Rows));
        }
    }

    /// <summary>
    /// <see cref="EngineOptions.MaxStepStretch"/> (#1685): the target is a multiple of the decode-only step of the decoding rows. Two sequences
    /// decode in 2.1 ms, so a stretch of 3 allows 6.3 ms: 86 rows, rounded down to 64 (two 32-row tiles). Off (0) the prompt rides one step of
    /// all its rows; an absolute <see cref="EngineOptions.MaxInterTokenLatency"/> replaces the stretch (8 ms: 96 rows).
    /// </summary>
    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(3, 0, 64)]
    [InlineData(3, 8, 96)]
    public async Task StretchBound_IsRelativeToTheDecodeStep(double stretch, int targetMs, int maxRows)
    {
        var (d, e) = Create(targetMs > 0 ? TimeSpan.FromMilliseconds(targetMs) : null, stretch: stretch);
        using (e)
        {
            using var cts = new CancellationTokenSource();
            var running = Enumerable.Range(0, 2).Select(i => e.Submit(Req(((char)('r' + i)).ToString(), LongContext), cts.Token)).ToList();
            await T.WaitUntil(() => d.Steps.Count > 20);

            string prompt = new('b', 300);
            int length = T.Prompt(prompt).Length;
            int start = d.Steps.Count;
            var prompted = e.Submit(Req(prompt, LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > start + 60));
            var rows = d.Steps.ToList().Skip(start).Where(s => s.Count(x => x.Rows == 1) >= 2 && s.Any(x => x.Rows > 1)).Select(s => s.Sum(x => x.Rows)).ToList();
            Assert.NotEmpty(rows);
            if (maxRows == 0)
            {
                Assert.Contains(rows, r => r >= length);
            }
            else
            {
                // The last chunk may take a short rest (at most half a chunk) with it.
                Assert.All(rows.SkipLast(1), r => Assert.True(r <= maxRows, string.Join(",", rows)));
                Assert.Contains(maxRows, rows);
            }

            cts.Cancel();
            await Task.WhenAll(running.Append(prompted).Select(h => h.CompleteAsync()));
        }
    }

    /// <summary>
    /// A latency-bounded prompt whose rest after a chunk is at most half the chunk takes that rest in the same step (#1685): a separate step
    /// of a few rows would cost the running streams another prompt-bearing gap.
    /// </summary>
    [Fact]
    public async Task ShortRest_RidesTheLastBoundedChunk()
    {
        var (d, e) = Create(null, stretch: 3);
        using (e)
        {
            using var cts = new CancellationTokenSource();
            var running = Enumerable.Range(0, 2).Select(i => e.Submit(Req(((char)('r' + i)).ToString(), LongContext), cts.Token)).ToList();
            await T.WaitUntil(() => d.Steps.Count > 20);

            // 62 prompt rows per bounded step (64 rows with the two decode rows): 140 rows take 62 + 78, not 62 + 62 + 16.
            string prompt = new('b', 139);
            int length = T.Prompt(prompt).Length;
            Assert.Equal(140, length);
            int start = d.Steps.Count;
            var prompted = e.Submit(Req(prompt, LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > start + 20));
            var chunks = d.Steps.ToList().Skip(start).SelectMany(s => s.Where(x => x.Rows > 1)).Select(x => x.Rows).ToList();
            Assert.Equal([62, 78], chunks);

            cts.Cancel();
            await Task.WhenAll(running.Append(prompted).Select(h => h.CompleteAsync()));
        }
    }

    /// <summary>
    /// Token-tile edges (#1777, <see cref="EngineOptions.TileEdgeSteps"/>): a device whose prompt-sized GEMMs run whole 64-row tiles above 32
    /// rows (3 ms per tile; up to 32 rows the decode-sized GEMMs take the step, as Vulkan's K-quant <c>gemm_kq</c> up to 64 rows beside its
    /// 128-row tiles). An 8 ms target fits 60 rows on that device, but 33-60 rows pay for a whole tile: with tile edges every bounded step
    /// stops at half a tile (2 decode + 30 prompt rows), and the short rest does not ride the last chunk (it would start that tile).
    /// Without them the steps take 33-63 rows. The bound runs on the generic step cost model until a few prompt-bearing steps were priced,
    /// so a first prompt warms the prices up.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task BoundedSteps_StopAtTileEdges(bool tileEdges)
    {
        static double Device(int rows) => 2 + 0.05 * rows + (rows <= 32 ? 0 : 3 * ((rows + 63) / 64));
        var (d, e) = Create(TimeSpan.FromMilliseconds(8), granule: 64, device: Device, tileEdges: tileEdges);
        using (e)
        {
            using var cts = new CancellationTokenSource();
            var running = Enumerable.Range(0, 2).Select(i => e.Submit(Req(((char)('r' + i)).ToString(), LongContext), cts.Token)).ToList();
            await T.WaitUntil(() => d.Steps.Count > 20);

            // A first prompt prices the prompt-bearing steps (until then the bound runs on the generic step cost model).
            int warm = d.Steps.Count;
            var first = e.Submit(Req(new string('c', 300), LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > warm + 40));
            string prompt = new('b', 300);
            int start = d.Steps.Count;
            var prompted = e.Submit(Req(prompt, LongContext), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > start + 60));
            var rows = d.Steps.ToList().Skip(start).Where(s => s.Count(x => x.Rows == 1) >= 2 && s.Any(x => x.Rows > 1)).Select(s => s.Sum(x => x.Rows)).ToList();
            Assert.NotEmpty(rows);
            if (tileEdges)
            {
                Assert.All(rows, r => Assert.True(r <= 32, string.Join(",", rows)));
                Assert.Contains(32, rows);
            }
            else
            {
                Assert.Contains(rows, r => r > 32);
            }

            cts.Cancel();
            await Task.WhenAll(running.Append(first).Append(prompted).Select(h => h.CompleteAsync()));
        }
    }
}
