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

    /// <summary>
    /// Token tiles (#1777): #1761's Qwen3.8-27B Q4_K_M steps on Vulkan (RTX 4090, 4 decode rows, GPU ms). A step that spills past a tile
    /// edge pays for the whole tile: 4 + 124 rows 78.2 ms, 4 + 128 rows 118.0 ms. Without the tile term the fit prices both alike; with it
    /// the step past the edge costs a tile more, and so does a step past half a tile (4 + 60 against 4 + 92 rows).
    /// </summary>
    [Fact]
    public void TileTerm_PricesTheTileAStepStarts()
    {
        (int Prompt, double Ms)[] steps = [(32, 39.8), (60, 51.2), (64, 71.8), (96, 74.8), (124, 78.2), (128, 118.0), (192, 119.4), (256, 151.8), (512, 239.7)];
        var tiled = new PromptRowCost(128);
        var plain = new PromptRowCost();
        for (int i = 0; i < 10; i++)
        {
            foreach (var c in new[] { tiled, plain })
            {
                c.Observe(4, 0, 21.7);
                foreach (var (prompt, ms) in steps)
                {
                    c.Observe(4, prompt, ms);
                }
            }
        }

        Assert.True(tiled.TileMs > 10, $"tile {tiled.TileMs}");
        Assert.True(tiled.StepMs(4, 128)!.Value - tiled.StepMs(4, 124)!.Value > 10);
        Assert.True(tiled.StepMs(4, 64)!.Value - tiled.StepMs(4, 60)!.Value > 10);
        Assert.True(plain.StepMs(4, 128)!.Value - plain.StepMs(4, 124)!.Value < 2);
        // The tiled fit is closer to every measured step than the plain one.
        double Error(PromptRowCost c) => steps.Sum(s => Math.Abs(c.StepMs(4, s.Prompt)!.Value - s.Ms));
        Assert.True(Error(tiled) < 0.5 * Error(plain), $"{Error(tiled)} vs {Error(plain)}");
    }

    /// <summary>Steps that cost the same per row on both sides of the tile edges get no tile price: the fit is the plain one.</summary>
    [Fact]
    public void TileTerm_IsZeroWhereRowsCostTheSame()
    {
        var c = new PromptRowCost(128);
        for (int i = 0; i < 20; i++)
        {
            c.Observe(16, 0, 21.0);
            foreach (int prompt in new[] { 16, 48, 64, 112, 128, 256, 1024 })
            {
                c.Observe(16, prompt, 22.5 + 0.11 * prompt);
            }
        }

        Assert.Equal(0, c.TileMs, 3);
        Assert.Equal(0.11, c.PerRowMs, 3);
        Assert.Equal(21.0 + 1.5 + 0.11 * 200, c.StepMs(16, 200)!.Value, 1);
    }

    /// <summary>Tile counts and edges: none up to half a tile, then one per whole tile; edges at half a tile and whole tiles.</summary>
    [Fact]
    public void TileEdges()
    {
        var c = new PromptRowCost(128);
        Assert.Equal([0, 0, 1, 1, 2, 2], new[] { 1, 64, 65, 128, 129, 256 }.Select(c.Tiles));
        Assert.Equal([40, 64, 64, 64, 128, 128, 256], new[] { 40, 64, 65, 127, 128, 255, 256 }.Select(c.EdgeAtOrBelow));
        Assert.Equal([40, 64, 128, 128, 256], new[] { 40, 64, 65, 128, 129 }.Select(c.EdgeAtOrAbove));
        var none = new PromptRowCost();
        Assert.Equal(0, none.Tiles(1000));
        Assert.Equal(100, none.EdgeAtOrBelow(100));
    }
}

