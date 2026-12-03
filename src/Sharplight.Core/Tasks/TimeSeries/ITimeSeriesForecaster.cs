using Sharplight.Tasks;

namespace Sharplight.TimeSeries;

/// <summary>
/// Probabilistic time-series forecasting (kind <see cref="Models.ModelKinds.TimeSeriesForecasting"/>: Chronos, Chronos-Bolt, TimesFM, Moirai): the history of one or
/// more series in, quantile forecasts of the next steps out. One request-based method does it all; models with group attention (<see cref="SupportsCovariates"/>:
/// Chronos-2, Moirai 1.x / 2.0) forecast the targets of a request jointly, with covariates, the others forecast every target on its own (batched into shared
/// model passes where the model has a batched graph). <see cref="TimeSeriesForecasterExtensions"/> adds helpers for a single history and for a list of
/// independent histories. Follows the task-client pattern of every model kind (<see cref="ITaskClient"/>); the call runs the compiled graphs off the caller's
/// thread, one request at a time.
/// </summary>
public interface ITimeSeriesForecaster : ITaskClient
{
    /// <summary>The most recent observations the model looks at; older history is ignored.</summary>
    public int ContextLength { get; }

    /// <summary>
    /// The steps one model pass predicts, the horizon used when neither <see cref="TimeSeriesForecastOptions.Horizon"/> nor the covariates' known futures set one.
    /// Longer horizons are predicted autoregressively (with a quality loss the model cards warn about), except by masked-encoder models (Moirai 1.x), which predict
    /// any horizon up to their limit in one pass.
    /// </summary>
    public int DefaultHorizon { get; }

    /// <summary>The quantile levels the model predicts natively (other levels are interpolated between them).</summary>
    public IReadOnlyList<float> QuantileLevels { get; }

    /// <summary>
    /// Whether the model forecasts the targets of a <see cref="TimeSeriesForecastRequest"/> jointly and uses its covariates (Chronos-2, Moirai 1.x / 2.0). When false,
    /// <see cref="ForecastAsync"/> forecasts every target on its own (the targets then need not be aligned or of the same length) and rejects covariates.
    /// </summary>
    public bool SupportsCovariates => false;

    /// <summary>Forecasts the steps after the histories of a request (see <see cref="TimeSeriesForecastRequest"/>).</summary>
    /// <param name="request">The targets and covariates.</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults; without a horizon, the length of the covariates' known futures (when there
    /// are any) or <see cref="DefaultHorizon"/>.</param>
    /// <param name="cancellationToken">Stops the forecast between model passes.</param>
    /// <returns>One forecast per target, in the order of <see cref="TimeSeriesForecastRequest.Targets"/>.</returns>
    /// <exception cref="ArgumentException">The request has no target, a target is empty or has no observed value, or (for models that forecast jointly) the series' lengths disagree.</exception>
    /// <exception cref="NotSupportedException">The request has covariates and the model does not support them (<see cref="SupportsCovariates"/>).</exception>
    public Task<TimeSeriesForecastResult> ForecastAsync(TimeSeriesForecastRequest request, TimeSeriesForecastOptions? options = null,
        CancellationToken cancellationToken = default);
}
