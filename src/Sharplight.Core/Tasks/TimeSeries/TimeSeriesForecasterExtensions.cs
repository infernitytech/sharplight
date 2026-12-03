namespace Sharplight.TimeSeries;

/// <summary>Helpers over <see cref="ITimeSeriesForecaster.ForecastAsync"/> for forecasts of plain histories.</summary>
public static class TimeSeriesForecasterExtensions
{
    extension(ITimeSeriesForecaster forecaster)
    {
        /// <summary>Forecasts the steps after one univariate history.</summary>
        /// <param name="history">The observations, oldest first, at a regular interval; <see cref="float.NaN"/> marks a missing value.</param>
        /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
        /// <param name="cancellationToken">Stops the forecast between model passes.</param>
        /// <exception cref="ArgumentException">The history is empty or has no observed value.</exception>
        public async Task<TimeSeriesForecast> ForecastSeriesAsync(ReadOnlyMemory<float> history, TimeSeriesForecastOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(forecaster);
            var result = await forecaster.ForecastAsync(TimeSeriesForecastRequest.Univariate(history), options, cancellationToken).ConfigureAwait(false);
            return result.Targets[0];
        }

        /// <summary>
        /// Forecasts several independent univariate series, one forecast per history (in their order); the series need not be aligned or of the same length.
        /// Models without joint forecasting (<see cref="ITimeSeriesForecaster.SupportsCovariates"/> false) take the histories as one request, so those with a batched
        /// graph (Chronos-Bolt; Chronos-T5's sample paths) forecast several series per model pass; joint models (Chronos-2, Moirai) forecast each history as a request
        /// of its own, so that the series do not influence each other (pass a <see cref="TimeSeriesForecastRequest"/> to forecast them as a group).
        /// Sampling models draw every series with the same <see cref="TimeSeriesForecastOptions.Seed"/>.
        /// </summary>
        /// <param name="histories">The observations of every series, oldest first; <see cref="float.NaN"/> marks a missing value.</param>
        /// <param name="options">Request settings shared by all series, or <see langword="null"/> for the defaults.</param>
        /// <param name="cancellationToken">Stops the forecast between model passes.</param>
        /// <returns>One forecast per history.</returns>
        /// <exception cref="ArgumentException">There is no history, or a history is empty or has no observed value.</exception>
        public async Task<IReadOnlyList<TimeSeriesForecast>> ForecastSeriesBatchAsync(IReadOnlyList<ReadOnlyMemory<float>> histories,
            TimeSeriesForecastOptions? options = null, CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(forecaster);
            TimeSeriesHistory.Validate(histories);
            if (!forecaster.SupportsCovariates)
            {
                return (await forecaster.ForecastAsync(new TimeSeriesForecastRequest { Targets = histories }, options, cancellationToken).ConfigureAwait(false)).Targets;
            }

            var forecasts = new TimeSeriesForecast[histories.Count];
            for (int i = 0; i < forecasts.Length; i++)
            {
                forecasts[i] = await forecaster.ForecastSeriesAsync(histories[i], options, cancellationToken).ConfigureAwait(false);
            }

            return forecasts;
        }
    }
}
