namespace Sharplight.TimeSeries;

/// <summary>Validation of the forecast horizon shared by the forecasters of models with a longest horizon.</summary>
internal static class TimeSeriesHorizon
{
    /// <summary>Rejects a horizon below one step or beyond the model's longest horizon.</summary>
    /// <param name="horizon">The requested number of steps.</param>
    /// <param name="maxHorizon">The longest horizon of the model.</param>
    /// <returns><paramref name="horizon"/>.</returns>
    /// <exception cref="ArgumentOutOfRangeException">The horizon is below one or exceeds <paramref name="maxHorizon"/> (reported for the <c>options</c> argument).</exception>
    public static int Check(int horizon, int maxHorizon)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(horizon, 1, "options");
        if (horizon > maxHorizon)
        {
            throw new ArgumentOutOfRangeException("options", $"The horizon {horizon} exceeds the model's longest horizon {maxHorizon}.");
        }

        return horizon;
    }
}
