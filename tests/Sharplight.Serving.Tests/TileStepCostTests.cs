using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>The tile-aware step prices of <see cref="TileStepCost"/>.</summary>
public sealed class TileStepCostTests
{
    /// <summary>Prompt steps whose cost follows whole tiles of 128 rows: 5 ms per tile, 0.002 ms per row, 10 ms per decode step.</summary>
    private static TileStepCost Tiled()
    {
        var cost = new TileStepCost(128);
        for (int i = 0; i < 40; i++)
        {
            cost.Observe(16, 0, 10);
            int prompt = 100 + 37 * i % 700;
            int rows = 16 + prompt;
            cost.Observe(16, prompt, 10 + 5 * ((rows + 127) / 128) + 0.002 * rows);
        }

        return cost;
    }

    [Fact]
    public void FitsTheTileCostOfTiledSteps()
    {
        var cost = Tiled();
        Assert.True(cost.Fitted);
        Assert.InRange(cost.TileMs, 4.9, 5.1);
        Assert.InRange(cost.RowMs, 0.0015, 0.0025);

        // 266 rows: holding 10 back drops the third tile; 250 rows: holding 10 drops nothing but the rows.
        Assert.InRange(cost.SavedMs(266, 10)!.Value, 4.9, 5.1);
        Assert.InRange(cost.SavedMs(250, 10)!.Value, 0, 0.03);
    }

    [Fact]
    public void LinearStepsHaveNoTileCost()
    {
        var cost = new TileStepCost(128);
        for (int i = 0; i < 40; i++)
        {
            int prompt = 100 + 37 * i % 700;
            cost.Observe(16, prompt, 12 + 0.05 * (16 + prompt));
        }

        Assert.True(cost.Fitted);
        Assert.InRange(cost.TileMs, 0, 0.05);
        Assert.InRange(cost.SavedMs(266, 10)!.Value, 0.45, 0.55);
    }

    [Fact]
    public void HeldRowsArePricedOnDecodeStepsThatCarryThem()
    {
        var cost = Tiled();
        // Before such steps were seen, the fit's row price applies.
        Assert.InRange(cost.HeldMs(10)!.Value, 0, 0.03);
        for (int i = 0; i < 5; i++)
        {
            cost.Observe(16, 10, 12.5);
        }

        Assert.InRange(cost.HeldMs(10)!.Value, 2.4, 2.6);
        Assert.Equal(32, cost.HeldMaxRows);
    }

    [Fact]
    public void NoPricesBeforeEnoughSteps()
    {
        var cost = new TileStepCost(128);
        cost.Observe(16, 300, 30);
        Assert.False(cost.Fitted);
        Assert.Null(cost.SavedMs(266, 10));
        Assert.Null(cost.HeldMs(10));
    }

    /// <summary>
    /// Steps of 16 decode rows (12 ms alone) carrying <paramref name="rowMs"/>(prompt rows) per prompt row, as measured on a dense FP8 model
    /// (rising: prompt rows ride the decode step's weight reads until the GEMMs turn compute-bound) or a mixture of experts (falling).
    /// </summary>
    private static TileStepCost Marginal(Func<int, double> rowMs)
    {
        var cost = new TileStepCost(128);
        int[] prompts = [48, 112, 176, 240, 368, 496, 752, 240, 496, 112, 752];
        foreach (int p in prompts)
        {
            cost.Observe(16, 0, 12);
            cost.Observe(16, p, 12 + p * rowMs(p));
        }

        return cost;
    }

    [Fact]
    public void RisingRowPricesPreferSmallChunks()
    {
        // 0.015 ms per row at 48 rows to 0.052 at 752 (Qwen3-8B-FP8, 16 decode rows; benchmarks.md §R47).
        var cost = Marginal(p => 0.013 + 0.00005 * p);
        Assert.InRange(cost.MarginalRowMs(256)!.Value, 0.023, 0.026);
        Assert.True(cost.PrefersSmallChunks(256, 768));
    }

    [Fact]
    public void FallingOrFlatRowPricesKeepLargeChunks()
    {
        Assert.False(Marginal(p => 0.065 - 0.00002 * p).PrefersSmallChunks(256, 768));
        Assert.False(Marginal(_ => 0.05).PrefersSmallChunks(256, 768));
        // A fixed price per prompt-bearing step (1.5 ms) and 0.05 ms per row, as on a mixture of experts: large chunks are cheaper per row.
        Assert.False(Marginal(p => 1.5 / p + 0.05).PrefersSmallChunks(256, 768));
    }

    [Fact]
    public void NoChunkPreferenceBeforeEnoughSteps()
    {
        var cost = new TileStepCost(128);
        cost.Observe(16, 0, 12);
        cost.Observe(16, 100, 14);
        cost.Observe(16, 700, 50);
        Assert.Null(cost.MarginalRowMs(256));
        Assert.False(cost.PrefersSmallChunks(256, 768));
    }
    /// <summary>Steps of 16 decode rows (12 ms alone) with <paramref name="prompt"/> prompt rows at <paramref name="rowMs"/> per row.</summary>
    private static void Chunk(TileStepCost cost, int prompt, double rowMs, int padRows = 0)
    {
        cost.Observe(16, 0, 12);
        cost.Observe(16, prompt, 12 + (prompt + padRows) * rowMs, padRows);
    }

    [Fact]
    public void SmallChunksAreMeasuredOnTheirOwnTilesBeforeTheyAreRefused()
    {
        // A server running large chunks (6 tiles of 128 rows) sees few smaller steps: here one wave tail of 3 tiles, partly filled and dear
        // per row. Before #674 that price stood for the 2-tile chunks and kept the large ones for good.
        var cost = new TileStepCost(128);
        for (int i = 0; i < 4; i++)
        {
            Chunk(cost, 752, 0.10);
        }

        Chunk(cost, 250, 0.16);
        Assert.True(cost.PrefersSmallChunks(256, 768));

        // Two steps of the small chunks' own tiles decide.
        Chunk(cost, 240, 0.075);
        Assert.True(cost.PrefersSmallChunks(256, 768));
        Chunk(cost, 240, 0.075);
        Assert.True(cost.PrefersSmallChunks(256, 768));

        var dear = new TileStepCost(128);
        for (int i = 0; i < 4; i++)
        {
            Chunk(dear, 752, 0.10);
        }

        Chunk(dear, 240, 0.12);
        Chunk(dear, 240, 0.12);
        Assert.False(dear.PrefersSmallChunks(256, 768));
    }

    [Fact]
    public void ChunkChoiceHasHysteresis()
    {
        var cost = new TileStepCost(128);
        for (int i = 0; i < 4; i++)
        {
            Chunk(cost, 752, 0.10);
        }

        // 0.093 of 0.1: within the margin, large chunks stay.
        for (int i = 0; i < 3; i++)
        {
            Chunk(cost, 240, 0.093);
        }

        Assert.False(cost.PrefersSmallChunks(256, 768));

        // 0.08: small chunks are chosen, and stay while they save more than 5 %.
        for (int i = 0; i < 40; i++)
        {
            Chunk(cost, 240, 0.08);
        }

        Assert.True(cost.PrefersSmallChunks(256, 768));
        for (int i = 0; i < 40; i++)
        {
            Chunk(cost, 240, 0.093);
        }

        Assert.True(cost.PrefersSmallChunks(256, 768));

        // 0.097 of 0.1: back to large chunks.
        for (int i = 0; i < 40; i++)
        {
            Chunk(cost, 240, 0.097);
        }

        Assert.False(cost.PrefersSmallChunks(256, 768));
    }

    [Fact]
    public void PadRowsCountAsPromptRows()
    {
        // 230 prompt rows padded by 10 to a 64-row bucket, at 0.08 ms per row run: the price per row is 0.08, not 0.08 · 240 / 230.
        var cost = new TileStepCost(128);
        Chunk(cost, 230, 0.08, padRows: 10);
        Chunk(cost, 230, 0.08, padRows: 10);
        Assert.InRange(cost.MarginalRowMs(256)!.Value, 0.0799, 0.0801);

        // Held rows are classified by their prompt rows: 4 prompt rows padded by 44 are a held-row step, priced with their pad rows.
        var held = new TileStepCost(128);
        for (int i = 0; i < 3; i++)
        {
            held.Observe(16, 0, 12);
            held.Observe(16, 4, 14, padRows: 44);
        }

        Assert.InRange(held.HeldMs(4)!.Value, 1.99, 2.01);
    }
    [Fact]
    public void HostStallsCountAtMostAQuarterOverThePrice()
    {
        // Steps of a 2-tile shape at 0.075 ms per row, then one that waited 35 ms for the host: it raises the price by at most a quarter of
        // one step's share, so the small chunks keep winning against large ones at 0.1 ms per row.
        var cost = new TileStepCost(128);
        for (int i = 0; i < 4; i++)
        {
            Chunk(cost, 752, 0.10);
        }

        for (int i = 0; i < 8; i++)
        {
            Chunk(cost, 240, 0.075);
        }

        cost.Observe(16, 0, 12);
        cost.Observe(16, 240, 12 + 240 * 0.075 + 35);
        Assert.InRange(cost.MarginalRowMs(256)!.Value, 0.075, 0.075 * 1.25);
        Assert.True(cost.PrefersSmallChunks(256, 768));
    }
}
