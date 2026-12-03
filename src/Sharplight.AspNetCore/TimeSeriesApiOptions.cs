using Sharplight.TimeSeries;

namespace Sharplight.AspNetCore;

/// <summary>Default model and limits of <c>/v1/timeseries/forecast</c> (the forecasters a host serves, by the name clients pass as <c>model</c>).
/// The models are registered with <c>AddSharplightTimeSeriesForecaster</c>; their <c>configure</c> callbacks and an instance registered in the container set the limits and defaults.
/// </summary>
public sealed class TimeSeriesApiOptions
{
    /// <summary>Forecasters by name.</summary>
    internal Dictionary<string, ITimeSeriesForecaster> Forecasters { get; } = new(StringComparer.Ordinal);

    /// <summary>Forecaster used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultForecaster { get; set; }

    /// <summary>Most series in one request (<c>series</c>, plus <c>covariates</c>).</summary>
    public int MaxSeries { get; set; } = 1024;

    /// <summary>Longest accepted <c>horizon</c> (long horizons run the model autoregressively, one pass per block).</summary>
    public int MaxHorizon { get; set; } = 1024;

    /// <summary>Most sample paths a request may ask sampling models for (<c>samples</c>).</summary>
    public int MaxSamples { get; set; } = 1000;

    /// <summary>Largest accepted request body.</summary>
    public long MaxRequestBodyBytes { get; set; } = 16 * 1024 * 1024;
}
