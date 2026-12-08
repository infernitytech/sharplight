using Sharplight.Llm;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The decoder's step views are borrowed (#1512, docs/api/buffers.md): <see cref="IBatchDecoder.Step"/>'s logits and
/// <see cref="IBatchDecoder.HiddenStates"/> are valid until the next step. Debug builds guard them (<see cref="StepViewGuard"/>); Release builds
/// hand them through untouched. Sampling a token does not allocate per step.
/// </summary>
public class BorrowedStepViewTests
{
    [Fact]
    public void Step_views_are_valid_until_the_next_step()
    {
        var guard = new StepViewGuard();
        float[] logits = [1, 2, 3, 4];
        guard.Advance();
        var views = guard.Guard([logits.AsMemory(0, 2), Memory<float>.Empty, logits.AsMemory(2)]);
        var hidden = guard.Guard((ReadOnlyMemory<float>)logits.AsMemory(1, 2));
        Assert.Equal([1f, 2f], views[0].Span.ToArray());
        Assert.True(views[1].IsEmpty);
        views[2].Span[0] = 7;   // in place, as masking does
        Assert.Equal(7f, logits[2]);
        Assert.Equal([2f, 7f], hidden.Span.ToArray());

        guard.Advance();
#if DEBUG
        Assert.Throws<InvalidOperationException>(() => views[0].Span[0]);
        Assert.Throws<InvalidOperationException>(() => hidden.Span[0]);
#else
        // Release: no wrapper, no cost; the contract is the XML doc.
        Assert.Equal(1f, views[0].Span[0]);
        Assert.Equal(2f, hidden.Span[0]);
#endif
    }

    /// <summary>
    /// <see cref="Sampler"/> (the single-session generator's sampler) reuses its candidate and probability buffers: before #1512 every
    /// token allocated a probability array of the top-k size, the whole vocabulary without top-k (128 KB for 32k tokens).
    /// </summary>
    [Fact]
    public void Sampling_a_token_does_not_allocate_per_step()
    {
        const int Vocab = 32_000, Runs = 50;
        var logits = new float[Vocab];
        var rng = new Random(7);
        for (int i = 0; i < Vocab; i++)
        {
            logits[i] = (float)rng.NextDouble() * 4;
        }

        var sampler = new Sampler(new SamplingOptions { Temperature = 0.8f, TopK = 0, TopP = 0.95f, Seed = 1 });
        sampler.Sample(logits);   // warm-up: the buffers grow once
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int r = 0; r < Runs; r++)
        {
            sampler.Sample(logits);
        }

        long perToken = (GC.GetAllocatedBytesForCurrentThread() - before) / Runs;
        TestContext.Current.TestOutputHelper?.WriteLine($"Sampler.Sample over {Vocab} logits: {perToken} B per token");
        Assert.True(perToken < 1024, $"{perToken} B per token");
    }
}
