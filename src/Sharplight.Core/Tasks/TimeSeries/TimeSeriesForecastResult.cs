namespace Sharplight.TimeSeries;

/// <summary>The result of <see cref="ITimeSeriesForecaster.ForecastAsync"/>.</summary>
/// <param name="Targets">The forecast of every target, in the order of <see cref="TimeSeriesForecastRequest.Targets"/>.</param>
public sealed record TimeSeriesForecastResult(IReadOnlyList<TimeSeriesForecast> Targets);
