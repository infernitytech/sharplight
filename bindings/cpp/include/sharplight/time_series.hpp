// Sharplight C++ bindings: time series forecasting (docs/c-api.md, "Time series").
#pragma once

#include "tasks.hpp"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

/// A covariate of a joint forecast (models that take covariates: Chronos-2, Moirai): a related series that is not forecast itself
/// (sharplight_covariate).
struct Covariate {
    /// nullopt = "covariate_<i>".
    std::optional<std::string> name;
    /// As long as the series' histories and aligned with them; NaN = missing.
    std::vector<float> history;
    /// Known-future covariates: one value per forecast step (NaN = unknown); nullopt for a past-only covariate.
    std::optional<std::vector<float>> future;
};

/// Options of Model::forecast (sharplight_forecast_options); 0 / nullopt = the model's default.
struct ForecastOptions {
    /// Steps to forecast.
    int32_t horizon = 0;
    /// Levels in (0, 1); empty = the model's own.
    std::vector<float> quantile_levels;
    /// The series are the targets of one multivariate forecast (aligned, of one length) that see each other (Chronos-2, Moirai).
    /// Implied by covariates.
    bool joint = false;
    /// Covariates of the joint forecast.
    std::vector<Covariate> covariates;
    /// Models with several patch sizes (Moirai 1.x) pick the one of the lowest validation loss.
    bool auto_patch = false;
    /// Reproducible sampling (Chronos T5).
    std::optional<uint64_t> seed;
    /// Sample paths of sampling models.
    int32_t samples = 0;
    /// Sampling temperature (> 0).
    float temperature = 0;
    int32_t top_k = 0;
    int32_t patch_size = 0;
    std::optional<Cancellation> cancellation;
};

/// The forecast of one series (sharplight_forecast).
struct Forecast {
    /// Forecast steps.
    size_t horizon = 0;
    /// The quantile levels, ascending.
    std::vector<float> quantile_levels;
    /// One forecast of `horizon` steps per level.
    std::vector<std::vector<float>> quantiles;
    /// The point forecast (the median for quantile models).
    std::vector<float> mean;

    /// The forecast of the quantile level nearest to `level` (within 1e-4); nullptr when there is none.
    const std::vector<float> *quantile(float level) const {
        for (size_t i = 0; i < quantile_levels.size() && i < quantiles.size(); ++i) {
            if (std::fabs(quantile_levels[i] - level) < 1e-4f) {
                return &quantiles[i];
            }
        }
        return nullptr;
    }
};

/// The result of Model::forecast: one forecast per series, in order (sharplight_forecast_result).
struct Forecasts {
    std::vector<Forecast> forecasts;
    double total_ms = 0;
};

namespace detail {

inline Forecasts forecast(sharplight_model *model, const std::vector<std::vector<float>> &series, const ForecastOptions &options) {
    std::vector<sharplight_series> raw_series;
    raw_series.reserve(series.size());
    for (const std::vector<float> &s : series) {
        raw_series.push_back({data_or_null(s), s.size()});
    }
    std::vector<sharplight_covariate> covariates;
    covariates.reserve(options.covariates.size());
    for (const Covariate &c : options.covariates) {
        sharplight_covariate raw{};
        raw.name = arg(c.name, "covariate name");
        raw.history = data_or_null(c.history);
        raw.history_length = c.history.size();
        if (c.future) {
            raw.future = data_or_null(*c.future);
            raw.future_length = c.future->size();
        }
        covariates.push_back(raw);
    }
    for (float level : options.quantile_levels) {
        if (!(level > 0.0f && level < 1.0f)) {
            throw Error(Status::invalid_argument, "quantile levels lie in (0, 1)");
        }
    }
    sharplight_forecast_options raw = SHARPLIGHT_FORECAST_OPTIONS_INIT;
    raw.flags = detail::flag(options.seed.has_value(), SHARPLIGHT_FORECAST_SEED) |
                detail::flag(options.auto_patch, SHARPLIGHT_FORECAST_AUTO_PATCH) |
                detail::flag(options.joint, SHARPLIGHT_FORECAST_JOINT);
    raw.cancellation = handle(options.cancellation);
    raw.quantile_levels = data_or_null(options.quantile_levels);
    raw.quantile_level_count = options.quantile_levels.size();
    raw.covariates = data_or_null(covariates);
    raw.covariate_count = covariates.size();
    raw.seed = options.seed.value_or(0);
    raw.horizon = options.horizon;
    raw.samples = options.samples;
    raw.temperature = options.temperature;
    raw.top_k = options.top_k;
    raw.patch_size = options.patch_size;
    sharplight_forecast_result *r = nullptr;
    check([&](char **e) { return sharplight_model_forecast(model, data_or_null(raw_series), raw_series.size(), &raw, &r, e); });
    Owned<sharplight_forecast_result> owned(r);
    Forecasts out;
    out.total_ms = field(r, &sharplight_forecast_result::total_ms);
    const sharplight_forecast *forecasts = field(r, &sharplight_forecast_result::forecasts, static_cast<const sharplight_forecast *>(nullptr));
    uint32_t stride = field(r, &sharplight_forecast_result::forecast_size);
    size_t count = forecasts != nullptr ? field(r, &sharplight_forecast_result::count) : 0;
    for (size_t i = 0; i < count; ++i) {
        const sharplight_forecast *f = at(forecasts, stride, i);
        Forecast forecast;
        forecast.horizon = field(f, &sharplight_forecast::horizon);
        size_t levels = field(f, &sharplight_forecast::quantile_count);
        const float *level_values = field(f, &sharplight_forecast::quantile_levels, static_cast<const float *>(nullptr));
        const float *quantiles = field(f, &sharplight_forecast::quantiles, static_cast<const float *>(nullptr));
        if (level_values == nullptr || quantiles == nullptr) {
            levels = 0;
        }
        forecast.quantile_levels = copy(level_values, levels);
        for (size_t q = 0; q < levels; ++q) {
            forecast.quantiles.push_back(copy(quantiles + q * forecast.horizon, forecast.horizon));
        }
        forecast.mean = copy(field(f, &sharplight_forecast::mean, static_cast<const float *>(nullptr)), forecast.horizon);
        out.forecasts.push_back(std::move(forecast));
    }
    return out;
}

} // namespace detail

} // namespace sharplight
