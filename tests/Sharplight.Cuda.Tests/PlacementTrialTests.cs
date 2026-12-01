namespace Sharplight.Cuda.Tests;

/// <summary>
/// The choice among a recording's arena placements (<see cref="PlacementTrial"/>, #608; no device): placements in turn, then the fastest
/// by its best replay, unless it beats the program's own placement by less than the margin.
/// </summary>
public sealed class PlacementTrialTests
{
    [Fact]
    public void TakesThePlacementsInTurnAndKeepsTheFastest()
    {
        var trial = new PlacementTrial(3);
        double[] ms = [1.00, 0.95, 0.97];
        for (int run = 0; run < PlacementTrial.Samples * 3; run++)
        {
            int placement = trial.Next();
            Assert.Equal(run % 3, placement);
            Assert.Equal(-1, trial.Chosen);
            trial.Record(placement, ms[placement] + 0.001 * run);
        }

        Assert.Equal(1, trial.Chosen);
        Assert.Equal(1, trial.Next());
        Assert.Equal(0.951, trial.Best[1], 6);
    }

    [Fact]
    public void KeepsTheProgramsPlacementWithinTheMargin()
    {
        var trial = new PlacementTrial(2);
        for (int run = 0; run < PlacementTrial.Samples * 2; run++)
        {
            int placement = trial.Next();
            trial.Record(placement, placement == 0 ? 1.0 : 1.0 - PlacementTrial.Margin / 2);
        }

        Assert.Equal(0, trial.Chosen);
    }

    [Fact]
    public void GivesUpWithoutMeasurements()
    {
        // Executions that are never replayed as graphs record nothing: the trial ends on the program's placement.
        var trial = new PlacementTrial(3);
        int runs = 0;
        while (trial.Chosen < 0)
        {
            trial.Next();
            Assert.True(++runs < 1000);
        }

        Assert.Equal(0, trial.Chosen);
    }
}
