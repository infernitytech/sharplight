using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <see cref="EngineOptions.MaxWaveHold"/> (#1763): prompts that arrive together at an idle engine stream their first token as soon as their
/// own prompt is in, but decode only once the whole wave is prefilled, so the wave's streams decode in step.
/// </summary>
public class WaveHoldTests
{
    private static GenerationRequest Req(string prompt, int max) => new()
    {
        PromptTokens = T.Prompt(prompt), MaxTokens = max, Sampling = SamplingOptions.Greedy,
    };

    private static (FakeBatchDecoder Decoder, InferenceEngine Engine) Create(TimeSpan? hold, TimeSpan stepDelay, StepCostModel? cost = null)
    {
        var d = new FakeBatchDecoder(8, contextLength: 4096, maxBatchTokens: 128) { StepDelay = stepDelay };
        d.Script("a", loop: true);
        var e = new InferenceEngine(d, new FakeTokenizer(), new EngineOptions { MinBatchTokens = 0, MaxWaveHold = hold, StepCost = cost });
        return (d, e);
    }

    /// <summary>
    /// Per step: whether it carries a decode row (a row of a slot whose prompt ended in an earlier step), and the slots whose prompt ends in
    /// it (their first logits row).
    /// </summary>
    private static List<(bool Decodes, List<int> PromptEnds)> Classify(IEnumerable<(int Slot, int Rows, bool Logits)[]> steps)
    {
        var done = new HashSet<int>();
        var result = new List<(bool, List<int>)>();
        foreach (var step in steps)
        {
            bool decodes = step.Any(x => done.Contains(x.Slot));
            var ends = step.Where(x => x.Logits && !done.Contains(x.Slot)).Select(x => x.Slot).ToList();
            done.UnionWith(ends);
            result.Add((decodes, ends));
        }

        return result;
    }

    [Fact]
    public void MaxWaveHold_IsOffByDefault()
    {
        Assert.Null(new EngineOptions().MaxWaveHold);
    }

    /// <summary>
    /// Four 201-token prompts at once on 128-row steps (~7 steps of prompt rows). Without a hold the first prompt is done after two steps
    /// and decodes beside the others' prompt chunks; with a hold no step decodes until the last prompt is in, while the first prompts
    /// still get their first token early, and then all four decode in every step.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task IdleEngineWave_DecodesInStepOnceAllPromptsAreIn(bool hold)
    {
        var ct = TestContext.Current.CancellationToken;
        var (d, e) = Create(hold ? TimeSpan.FromSeconds(30) : null, TimeSpan.FromMilliseconds(2));
        using (e)
        {
            var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('b' + i), 200), 8), ct)).ToList();
            await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));

            var steps = Classify(d.Steps.ToList());
            int ends = 0;
            int last = steps.FindIndex(s => (ends += s.PromptEnds.Count) == 4);
            int first = steps.FindIndex(s => s.PromptEnds.Count > 0);
            Assert.True(last > first, $"first prompt end {first}, last {last}");
            bool decodedEarly = steps.Take(last + 1).Any(s => s.Decodes);
            Assert.Equal(!hold, decodedEarly);
            if (hold)
            {
                // The wave decodes in step: four decode rows in each of the next steps.
                var all = d.Steps.ToList();
                Assert.All(all.Skip(last + 1).Take(4), s => Assert.Equal(4, s.Count(x => x.Rows == 1)));
            }
        }
    }

    /// <summary>
    /// The hold is bounded: with a hold shorter than the wave's prefill (real step time), the first prompts decode before the last prompt is in.
    /// </summary>
    [Fact]
    public async Task HoldEndsAtItsBound()
    {
        var ct = TestContext.Current.CancellationToken;
        var (d, e) = Create(TimeSpan.FromMilliseconds(15), TimeSpan.FromMilliseconds(10));
        using (e)
        {
            var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('b' + i), 200), 8), ct)).ToList();
            await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));

            var steps = Classify(d.Steps.ToList());
            int ends = 0;
            int last = steps.FindIndex(s => (ends += s.PromptEnds.Count) == 4);
            Assert.Contains(steps.Take(last + 1), s => s.Decodes);
        }
    }

    /// <summary>
    /// With measured step prices (a warm cost model), a wave whose remaining prompt rows are predicted to take longer than the hold is not held
    /// at all: 4 x 201 rows at 1 ms per row (~0.8 s) against a 300 ms hold. At 0.01 ms per row (~10 ms) the same wave is held.
    /// </summary>
    [Theory]
    [InlineData(1.0, false)]
    [InlineData(0.01, true)]
    public async Task PredictedLongWave_IsNotHeld(double perRowMs, bool held)
    {
        var ct = TestContext.Current.CancellationToken;
        var (d, e) = Create(TimeSpan.FromMilliseconds(300), TimeSpan.FromMilliseconds(2), new StepCostModel(fixedMs: 2, perRowMs: perRowMs, copyMs: 0, frozen: true));
        using (e)
        {
            // Warm the cost model (16 steps) with one request on the idle engine.
            await e.Submit(Req("w", 24), ct).CompleteAsync(ct);
            int start = d.Steps.Count;
            var handles = Enumerable.Range(0, 4).Select(i => e.Submit(Req(new string((char)('b' + i), 200), 8), ct)).ToList();
            await Task.WhenAll(handles.Select(h => h.CompleteAsync(ct)));

            var steps = Classify(d.Steps.ToList().Skip(start));
            int ends = 0;
            int last = steps.FindIndex(s => (ends += s.PromptEnds.Count) == 4);
            Assert.Equal(!held, steps.Take(last + 1).Any(s => s.Decodes));
        }
    }

    /// <summary>A prompt that arrives while another sequence decodes starts no wave: the running stream keeps decoding in every step.</summary>
    [Fact]
    public async Task PromptUnderLoad_IsNotHeld()
    {
        var ct = TestContext.Current.CancellationToken;
        var (d, e) = Create(TimeSpan.FromSeconds(30), TimeSpan.FromMilliseconds(1));
        using (e)
        {
            using var cts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            var running = e.Submit(Req("r", 4000), cts.Token);
            Assert.True(await T.WaitUntil(() => d.Steps.Count > 5));
            int start = d.Steps.Count;
            await e.Submit(Req(new string('b', 300), 4), ct).CompleteAsync(ct);
            var steps = Classify(d.Steps.ToList());
            Assert.All(steps.Skip(start), s => Assert.True(s.Decodes));

            cts.Cancel();
            await running.CompleteAsync(CancellationToken.None);
        }
    }
}
