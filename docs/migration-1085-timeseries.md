**Time series (`Sharplight.TimeSeries`)**

| Old (0.5) | New (0.6) | Kind |
| --- | --- | --- |
| `ITimeSeriesForecaster.ForecastAsync(ReadOnlyMemory<float> history, options, ct)` returning `TimeSeriesForecast` | removed from the interface; extension `forecaster.ForecastSeriesAsync(history, options, ct)` (`TimeSeriesForecasterExtensions`) | source / binary |
| `ITimeSeriesForecaster.ForecastBatchAsync(histories, options, ct)` | removed from the interface; extension `forecaster.ForecastSeriesBatchAsync(histories, options, ct)` (models without joint forecasting get one batched request; joint models one request per history) | source / binary |
| `ITimeSeriesForecaster.ForecastAsync(TimeSeriesForecastRequest, options, ct)` (default interface method) returning `TimeSeriesMultivariateForecast` | the one abstract interface method, returning `TimeSeriesForecastResult`; implementers must provide it. Models without covariates (`SupportsCovariates` false) now forecast the targets independently and accept targets of different lengths | source / binary |
| `TimeSeriesMultivariateForecast` | `TimeSeriesForecastResult` (same `Targets` property) | source / binary |
| `ITimeSeriesForecaster.PredictionLength` | `ITimeSeriesForecaster.DefaultHorizon` (the name the option `TimeSeriesForecastOptions.Horizon` falls back to) | source / binary |
| `TimeSeriesForecastOptions.Seed` (`int?`) | `long?` | source / binary |
| HTTP `POST /v1/timeseries/forecast`: `seed` had to fit 32 bits | any 64-bit integer | behavior |
