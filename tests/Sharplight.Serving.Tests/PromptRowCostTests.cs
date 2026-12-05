using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// <see cref="PromptRowCost"/> (#1555): the step price <see cref="EngineOptions.MaxInterTokenLatency"/> bounds steps with. The numbers are
/// the Gemma 4 E4B FP8 steps of the #1452 trace (RTX PRO 6000): decode-only ~5.8 ms, 54 prompt rows beside 4 decoding sequences ~7.6 ms,
/// a ~1K-row step ~20 ms.
/// </summary>
public class PromptRowCostTests
{
    [Fact]
    public void BeforeEnoughPromptSteps_NoPrice()
    {
        var c = new PromptRowCost();
        c.Observe(4, 0, 5.8);
        Assert.Null(c.StepMs(4, 54));
        for (int i = 0; i < 3; i++)
        {
            c.Observe(4, 54, 7.6);
        }

        Assert.False(c.Fitted);
        Assert.Null(c.StepMs(4, 54));
        c.Observe(4, 54, 7.6);
        Assert.True(c.Fitted);
        Assert.Equal(7.6, c.StepMs(4, 54)!.Value, 1);
    }

    /// <summary>Decode-only and prompt-bearing steps of two sizes: the prices of both sizes and of one between them come out of the fit.</summary>
    [Fact]
    public void PricesPromptRowsOverTheDecodeOnlyStep()
    {
        var c = new PromptRowCost();
        for (int i = 0; i < 20; i++)
        {
            c.Observe(4, 0, 5.8);
            c.Observe(4, 54, 7.6);
            c.Observe(4, 1020, 20.0);
        }

        Assert.Equal(5.8, c.StepMs(4, 0)!.Value, 2);
        Assert.Equal(7.6, c.StepMs(4, 54)!.Value, 1);
        Assert.Equal(20.0, c.StepMs(4, 1020)!.Value, 1);
        double mid = c.StepMs(4, 500)!.Value;
        Assert.InRange(mid, 7.6, 20.0);
    }

    /// <summary>
    /// The #1555 failure: the first large steps of a server are slow (new shapes, cold caches), and a bound that then runs only small steps
    /// never sees a large one again. The small steps it runs reprice themselves within a few steps instead of keeping the first price.
    /// </summary>
    [Fact]
    public void SmallStepsTheBoundRuns_PriceThemselves()
    {
        var c = new PromptRowCost();
        c.Observe(4, 0, 5.8);
        foreach (var (rows, ms) in new[] { (767, 30.2), (639, 28.7), (510, 26.3), (254, 24.7), (381, 48.7), (253, 24.7) })
        {
            c.Observe(2, rows, ms);
        }

        for (int i = 0; i < 60; i++)
        {
            c.Observe(4, 54, 7.6 + (i % 3 - 1) * 0.4);
        }

        Assert.InRange(c.StepMs(4, 54)!.Value, 7.0, 8.4);
    }

    /// <summary>Steps that recorded a new step shape and steps far slower than predicted (a host stall) are no price of their rows.</summary>
    [Fact]
    public void RecordedStepsAndStalls_AreLeftOut()
    {
        var c = new PromptRowCost();
        c.Observe(4, 0, 5.8);
        c.Observe(4, 0, 50, recorded: true);
        c.Observe(0, 1024, 214, recorded: true);
        for (int i = 0; i < 10; i++)
        {
            c.Observe(4, 54, 7.6);
            c.Observe(4, 1020, 20.0);
        }

        c.Observe(4, 54, 200);
        Assert.Equal(5.8, c.StepMs(4, 0)!.Value, 2);
        Assert.Equal(7.6, c.StepMs(4, 54)!.Value, 1);
    }

    /// <summary>A wave of prompts without decode rows pays what a one-row step pays for the step itself plus its prompt rows.</summary>
    [Fact]
    public void PromptStepsWithoutDecodeRows_CountOverTheOneRowStep()
    {
        var c = new PromptRowCost();
        c.Observe(1, 0, 5.0);
        for (int i = 0; i < 10; i++)
        {
            c.Observe(0, 100, 7.0);
            c.Observe(0, 1100, 17.0);
        }

        Assert.Equal(0.01, c.PerRowMs, 4);
        Assert.Equal(1.0, c.FixedMs, 2);
        Assert.Equal(5.0 + 1.0 + 0.01 * 600, c.StepMs(1, 600)!.Value, 2);
    }
}
