"""Moirai reference forecasts for tests/Sharplight.TimeSeries.Tests, in the format of reference_timesfm.py (same synthetic series). Writes
~/models/timeseries/refs/<model>.json.

    python -I tools/timeseries-reference/reference_moirai.py moirai-2.0-R-small moirai-1.1-R-small

Needs torch (CPU) and uni2ts (pip install --no-deps "uni2ts @ git+https://github.com/SalesforceAIResearch/uni2ts" plus einops, jaxtyping (with jax for
its PyTree), gluonts, lightning, huggingface_hub, safetensors, hydra-core); the models are expected under ~/models/timeseries/<name> (config.json and
model.safetensors of Salesforce/<name>). fedora-blackwell has the environment in ~/venvs/uni2ts.

- Moirai 2.0 (config with quantile_levels): Moirai2Forecast.predict with context_length = min(len(history), 1680) (the uni2ts notebook's context; no
  left padding of the context then), quantiles exact; the point forecast is the median. Levels other than the native 0.1 ... 0.9 interpolate as Sharplight
  does (edge-padded native forecasts, torch.quantile's linear rule).
- Moirai 1.1 (config with distr_output): MoiraiForecast at patch size 32 (the notebook's) and context_length = min(len(history), 1000), missing values
  zero-filled as gluonts' AddObservedValuesIndicator does. Per forecast step the mixture parameters after the domain maps ("params": weights (probs),
  student_t df/loc/scale, normal loc, negative_binomial total_count/logits, log_normal loc/scale) and the scaler's loc/scale, plus the quantiles and the mean
  of 20000 seeded samples (statistics only; torch's RNG is not reproduced).
- Moirai 1.1 with --auto (writes refs/<model>-auto.json): MoiraiForecast(patch_size="auto") at context_length 1000 (Sharplight's context), fed as
  gluonts feeds it: the history's last 1000 + horizon steps, left-padded with is_pad. Per case the validation loss of every patch size
  (MoiraiForecast._val_loss, SampleNLLLoss), the patch size forward() picks (argmin) and that size's distribution on the last 1000 steps as above
  (no samples).

    python -I tools/timeseries-reference/reference_moirai.py --auto moirai-1.1-R-small
- --multivariate (writes refs/<model>-multivariate.json, #112): requests with several targets and covariates in the format of reference_chronos2.py
  (per case "targets", "covariates" [{"name", "history", "future" or null}], "horizon", "levels", "forecasts" [{"quantiles", "mean"}] per target). The
  module is fed directly (MoiraiForecast._get_distr / Moirai2Forecast.forward with target_dim = targets, feat_dynamic_real for the covariates with a
  known future (history + horizon steps), past_feat_dynamic_real for the past-only ones), the whole history as the context (context_length = its
  length, so no gluonts padding or slicing); missing values are 0 with a false observation flag in every series (as AddObservedValuesIndicator; this
  bypasses Moirai2Forecast.predict, whose CausalMeanImputation and context slicing of feat_dynamic_real do not fit covariates with a future). Moirai 1.1
  (patch size 32): per target also "loc", "scale" and "params" as above, and the quantiles / mean of SAMPLES seeded samples.

    python -I tools/timeseries-reference/reference_moirai.py --multivariate moirai-2.0-R-small moirai-1.1-R-small moirai-moe-1.0-R-small
  Moirai-MoE (#218): MoiraiMoEForecast with target_dim / feat_dynamic_real / past_feat_dynamic_real; per target "steps" as for the univariate MoE
  (every target fed its Student-t locations), the quantiles / mean of MOE_SAMPLES seeded forward() paths.
- --auto --multivariate (writes refs/<model>-auto-multivariate.json, #218, Moirai 1.1): per case with a history longer than the horizon the validation
  loss of every patch size (MoiraiForecast._val_loss with context_length = history - horizon, i.e. the whole history as the validation window), the
  chosen patch size and per target ("distributions") that size's distribution on the whole history (loc, scale, params; no samples).

    python -I tools/timeseries-reference/reference_moirai.py --auto --multivariate moirai-1.1-R-small
- Moirai-MoE (config without patch sizes other than 16 whose weights hold encoder.centroid): MoiraiMoEForecast at context_length = min(len(history), 1000).
  The module is decoder-only: the last context row's mixture is the next patch, which is sampled and fed back (re-scaled with it) for the next. Per
  forecast patch j the reference feeds a fixed path (feed_j = the Student-t component's location of step j, mapped back to the series' scale) and
  writes that pass's scaler loc/scale, the mixture parameters of the patch's steps ("steps": [{"loc", "scale", "params", "feed"}]); plus the quantiles
  and mean of MOE_SAMPLES seeded forward() paths (statistics only).
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.expanduser("~/models/timeseries")
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SAMPLES = 20000


def cases():
    rng = np.random.default_rng(7)
    t = np.arange(400)
    seasonal = 10 + 0.02 * t + 3 * np.sin(2 * math.pi * t / 24) + rng.normal(0, 0.3, t.size)
    gaps = seasonal[:300].copy()
    gaps[[5, 6, 100, 101, 102, 250]] = np.nan
    gaps[:37] = np.nan
    long = 50 + 5 * np.sin(2 * math.pi * np.arange(2600) / 168) + rng.normal(0, 1, 2600)
    signed = 3 * np.sin(2 * math.pi * t[:250] / 50) + rng.normal(0, 0.5, 250) - 1
    return [
        ("seasonal", seasonal[:300], 64),
        ("gaps", gaps, 64),
        ("short", seasonal[:21] * 100, 24),
        ("constant", np.full(50, 4.0), 16),
        ("long_context", long, 64),
        ("long_horizon", seasonal[:300], 300),
        ("interpolated_levels", seasonal[:200], 32),
        ("signed", signed, 200),
    ]


def select(native, levels):
    """[horizon, 9] native quantiles -> [len(levels), horizon] as Sharplight's TimeSeriesQuantiles.Select."""
    if all(any(abs(l - n) < 1e-6 for n in LEVELS) for l in levels):
        return [native[:, LEVELS.index(next(n for n in LEVELS if abs(l - n) < 1e-6))].tolist() for l in levels]
    padded = np.sort(np.concatenate([native[:, :1], native, native[:, -1:]], axis=1), axis=1)
    out = []
    for level in levels:
        position = level * (padded.shape[1] - 1)
        low = int(math.floor(position))
        high = min(low + 1, padded.shape[1] - 1)
        out.append((padded[:, low] + (position - low) * (padded[:, high] - padded[:, low])).tolist())
    return out


def moirai2(path):
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    module = Moirai2Module.from_pretrained(path).eval()

    def forecast(history, horizon, levels):
        series = np.array(history, dtype=np.float32)
        model = Moirai2Forecast(module=module, prediction_length=horizon, context_length=min(len(series), 1680), target_dim=1,
                                feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        native = model.predict([series])[0].astype(np.float64)   # [9, horizon]
        native = native.T
        return {"quantiles": select(native, levels), "mean": native[:, LEVELS.index(0.5)].tolist()}

    return forecast


def moirai1(path, patch_size=32):
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    module = MoiraiModule.from_pretrained(path).eval()

    def forecast(history, horizon, levels):
        series = np.array(history, dtype=np.float32)
        context = min(len(series), 1000)
        series = series[-context:]
        observed = ~np.isnan(series)
        series = np.where(observed, series, 0).astype(np.float32)
        model = MoiraiForecast(module=module, prediction_length=horizon, context_length=context, patch_size=patch_size, num_samples=SAMPLES,
                               target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        with torch.no_grad():
            distr = model._get_distr(patch_size, torch.tensor(series)[None, :, None], torch.tensor(observed)[None, :, None],
                                     torch.zeros(1, context, dtype=torch.bool))
            start = math.ceil(context / patch_size)
            rows = [start + t // patch_size for t in range(horizon)]
            cols = [t % patch_size for t in range(horizon)]

            def at(x):
                return x[0, rows, cols].double().tolist()

            mixture = distr.base_dist
            student, normal, negbin, lognormal = mixture.components
            params = {
                "weights": mixture.weights.probs[0, rows, cols].double().tolist(),
                "student_t": {"df": at(student.df), "loc": at(student.loc), "scale": at(student.scale)},
                "normal": {"loc": at(normal.loc)},
                "negative_binomial": {"total_count": at(negbin.total_count), "logits": at(negbin.logits)},
                "log_normal": {"loc": at(lognormal.loc), "scale": at(lognormal.scale)},
            }
            loc = float(distr.loc[0, rows[0], 0])
            scale = float(distr.scale[0, rows[0], 0])
            torch.manual_seed(0)
            samples = distr.sample(torch.Size((SAMPLES,)))[:, 0, rows, cols].double().numpy()   # [samples, horizon]
        return {"quantiles": np.quantile(samples, levels, axis=0).tolist(),   # the samples' empirical quantiles, as for every sampling model
                "mean": samples.mean(axis=0).tolist(), "loc": loc, "scale": scale, "params": params, "patch_size": patch_size}

    return forecast


def moirai1_auto(path, context_length=1000):
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    module = MoiraiModule.from_pretrained(path).eval()

    def forecast(history, horizon, levels):
        series = np.array(history, dtype=np.float32)
        length = context_length + horizon
        window = series[-length:]
        pad = length - window.size
        observed = np.concatenate([np.zeros(pad, dtype=bool), ~np.isnan(window)])
        target = np.concatenate([np.zeros(pad, dtype=np.float32), np.where(np.isnan(window), 0, window)]).astype(np.float32)
        is_pad = np.concatenate([np.ones(pad, dtype=bool), np.zeros(window.size, dtype=bool)])
        model = MoiraiForecast(module=module, prediction_length=horizon, context_length=context_length, patch_size="auto", num_samples=100,
                               target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        assert model.past_length == length
        t, o, p = torch.tensor(target)[None, :, None], torch.tensor(observed)[None, :, None], torch.tensor(is_pad)[None, :]
        with torch.no_grad():
            losses = torch.stack([model._val_loss(patch_size=ps, target=t, observed_target=o, is_pad=p) for ps in module.patch_sizes])
            best = int(module.patch_sizes[int(losses.argmin(dim=0)[0])])
            distr = model._get_distr(best, t[:, -context_length:], o[:, -context_length:], p[:, -context_length:])
            entry = {"val_loss": losses[:, 0].double().tolist(), "patch_size": best}
            entry.update(distribution(distr, context_length, horizon, best))
        return entry

    return forecast


MOE_SAMPLES = int(os.environ.get("MOIRAI_MOE_SAMPLES", "4000"))   # the environment override is for quick parameter-only runs


def moirai_moe(path):
    from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
    module = MoiraiMoEModule.from_pretrained(path).eval()
    ps = 16

    def forecast(history, horizon, levels):
        series = np.array(history, dtype=np.float32)
        context = min(len(series), 1000)
        series = series[-context:]
        observed = ~np.isnan(series)
        series = np.where(observed, series, 0).astype(np.float32)
        model = MoiraiMoEForecast(module=module, prediction_length=horizon, context_length=context, patch_size=ps, num_samples=MOE_SAMPLES,
                                  target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0).eval()
        t, o, p = torch.tensor(series)[None, :, None], torch.tensor(observed)[None, :, None], torch.zeros(1, context, dtype=torch.bool)
        steps = []
        with torch.no_grad():
            target, observed_mask, sample_id, time_id, variate_id, prediction_mask = model._convert(ps, t, o, p)
            last = model.context_token_length(ps) - 1
            for j in range(model.prediction_token_length(ps)):
                distr = model.module(target, observed_mask, sample_id, time_id, variate_id, prediction_mask, torch.ones_like(time_id) * ps)
                row = last + j
                mixture = distr.base_dist
                student, normal, negbin, lognormal = mixture.components
                feed = (student.loc[0, row] * distr.scale[0, row, 0] + distr.loc[0, row, 0]).float()

                def at(x):
                    return x[0, row].double().tolist()

                params = {
                    "weights": mixture.weights.probs[0, row].double().tolist(),
                    "student_t": {"df": at(student.df), "loc": at(student.loc), "scale": at(student.scale)},
                    "normal": {"loc": at(normal.loc)},
                    "negative_binomial": {"total_count": at(negbin.total_count), "logits": at(negbin.logits)},
                    "log_normal": {"loc": at(lognormal.loc), "scale": at(lognormal.scale)},
                }
                steps.append({"loc": float(distr.loc[0, row, 0]), "scale": float(distr.scale[0, row, 0]), "params": params, "feed": feed.double().tolist()})
                target[0, row + 1] = feed
                prediction_mask[0, row + 1] = False
            torch.manual_seed(0)
            samples = model(t, o, p).double().numpy()[0]   # [samples, horizon]
        return {"quantiles": np.quantile(samples, levels, axis=0).tolist(), "mean": samples.mean(axis=0).tolist(), "steps": steps, "patch_size": ps}

    return forecast


def is_moe(path):
    with open(path + "/model.safetensors", "rb") as f:
        header = f.read(int.from_bytes(f.read(8), "little"))
    return b'"encoder.centroid"' in header


def distribution(distr, context, horizon, patch_size):
    start = math.ceil(context / patch_size)
    rows = [start + t // patch_size for t in range(horizon)]
    cols = [t % patch_size for t in range(horizon)]

    def at(x):
        return x[0, rows, cols].double().tolist()

    mixture = distr.base_dist
    student, normal, negbin, lognormal = mixture.components
    params = {
        "weights": mixture.weights.probs[0, rows, cols].double().tolist(),
        "student_t": {"df": at(student.df), "loc": at(student.loc), "scale": at(student.scale)},
        "normal": {"loc": at(normal.loc)},
        "negative_binomial": {"total_count": at(negbin.total_count), "logits": at(negbin.logits)},
        "log_normal": {"loc": at(lognormal.loc), "scale": at(lognormal.scale)},
    }
    return {"loc": float(distr.loc[0, rows[0], 0]), "scale": float(distr.scale[0, rows[0], 0]), "params": params}


def values(a):
    return [None if math.isnan(v) else float(v) for v in a]


def multivariate_cases():
    """(name, targets, covariates [(name, history, future or None)], horizon) in the spirit of reference_chronos2.py's multivariate cases."""
    rng = np.random.default_rng(11)
    t = np.arange(1400)
    # Two related targets: the second lags the first by 6 steps.
    a = 20 + 4 * np.sin(2 * math.pi * t / 48) + rng.normal(0, 0.2, t.size)
    b = 5 + 2 * np.sin(2 * math.pi * (t - 6) / 48) + rng.normal(0, 0.2, t.size)
    c = 1 + 0.01 * t + rng.normal(0, 0.1, t.size)
    # A target driven by a known-future promotion flag and a temperature, plus a past-only related series.
    promo = (rng.random(t.size) < 0.15).astype(np.float64)
    temperature = 15 + 8 * np.sin(2 * math.pi * t / 96) + rng.normal(0, 0.5, t.size)
    related = 3 + np.sin(2 * math.pi * t / 24) + rng.normal(0, 0.1, t.size)
    sales = 100 + 30 * promo + 1.5 * temperature + 4 * related + rng.normal(0, 2, t.size)
    temperature_gaps = temperature.copy()
    temperature_gaps[[310, 311, 400]] = np.nan
    # Gaps: the first target starts later (leading missing patches), the second has holes; the time ids follow the union of the targets.
    a_gaps = a[:300].copy()
    a_gaps[:70] = np.nan
    b_gaps = b[:300].copy()
    b_gaps[[5, 100, 101, 102, 250]] = np.nan
    return [
        ("multivariate", [a[:400], b[:400]], [], 48),
        ("three_targets", [a[:250], b[:250], c[:250]], [], 40),
        ("multivariate_gaps", [a_gaps, b_gaps], [], 64),
        ("multivariate_long_horizon", [a[:300], b[:300]], [], 150),
        ("covariates", [sales[:300]], [
            ("related", related[:300], None),
            ("promo", promo[:300], promo[300:348]),
            ("temperature", temperature_gaps[:300], temperature_gaps[300:348]),
        ], 48),
        ("covariates_long_horizon", [sales[:200]], [
            ("promo", promo[:200], promo[200:400]),
            ("related", related[:200], None),
        ], 200),
        ("targets_and_covariates", [sales[:300], temperature[:300]], [
            ("promo", promo[:300], promo[300:364]),
        ], 64),
    ]


def tensors(targets, covariates, horizon):
    """The forward() inputs of MoiraiForecast / Moirai2Forecast: zero-filled values with observation flags, batch 1."""
    def fill(x):
        x = np.asarray(x, dtype=np.float32)
        return torch.tensor(np.where(np.isnan(x), 0, x).astype(np.float32))[None], torch.tensor(~np.isnan(x))[None]

    target, observed = fill(np.stack(targets, axis=-1))
    context = target.shape[1]
    inputs = {"past_target": target, "past_observed_target": observed, "past_is_pad": torch.zeros(1, context, dtype=torch.bool)}
    known = [np.concatenate([h, f]) for _, h, f in covariates if f is not None]
    past = [h for _, h, f in covariates if f is None]
    if known:
        inputs["feat_dynamic_real"], inputs["observed_feat_dynamic_real"] = fill(np.stack(known, axis=-1))
    if past:
        inputs["past_feat_dynamic_real"], inputs["past_observed_feat_dynamic_real"] = fill(np.stack(past, axis=-1))
    return inputs, context, len(known), len(past)


def patch_moirai2_recursion():
    """uni2ts' Moirai2Forecast.forward feeds the first block of a horizon longer than one pass back with predict_token = num_predict_token, which only
    fits one target (the rows of all targets are predicted together). Rebuilds forward with the token count of the assigned rows (as the later blocks
    already use), so several targets recurse as one target does."""
    import inspect, re, textwrap
    import uni2ts.model.moirai2.forecast as forecast
    source = textwrap.dedent(inspect.getsource(forecast.Moirai2Forecast.forward))
    marker = re.compile(r"predict_token=self\.module\.num_predict_token,(\s*\)\s*expand_prediction_mask)")
    assert len(marker.findall(source)) == 1, "uni2ts' Moirai2Forecast.forward changed; check the multivariate recursion"
    namespace = {}
    exec(compile(marker.sub(r"predict_token=len(adjusted_assign_index),\1", source), forecast.__file__, "exec"), forecast.__dict__, namespace)
    forecast.Moirai2Forecast.forward = namespace["forward"]


def moirai2_multivariate(path):
    from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
    patch_moirai2_recursion()
    module = Moirai2Module.from_pretrained(path).eval()

    def forecast(targets, covariates, horizon, levels):
        inputs, context, known, past = tensors(targets, covariates, horizon)
        model = Moirai2Forecast(module=module, prediction_length=horizon, context_length=context, target_dim=len(targets),
                                feat_dynamic_real_dim=known, past_feat_dynamic_real_dim=past).eval()
        with torch.no_grad():
            native = model(**inputs).double().numpy()[0]   # [9, horizon(, targets)]
        if native.ndim == 2:
            native = native[:, :, None]
        out = []
        for d in range(len(targets)):
            q = native[:, :, d].T   # [horizon, 9]
            out.append({"quantiles": select(q, levels), "mean": q[:, LEVELS.index(0.5)].tolist()})
        return out

    return forecast


def moirai1_multivariate(path, patch_size=32):
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    module = MoiraiModule.from_pretrained(path).eval()

    def forecast(targets, covariates, horizon, levels):
        inputs, context, known, past = tensors(targets, covariates, horizon)
        dims = len(targets)
        model = MoiraiForecast(module=module, prediction_length=horizon, context_length=context, patch_size=patch_size, num_samples=SAMPLES,
                               target_dim=dims, feat_dynamic_real_dim=known, past_feat_dynamic_real_dim=past).eval()
        with torch.no_grad():
            distr = model._get_distr(patch_size, **inputs)
            torch.manual_seed(0)
            drawn = distr.sample(torch.Size((SAMPLES,)))   # [samples, 1, rows, max patch]
        start = dims * model.context_token_length(patch_size)
        tokens = model.prediction_token_length(patch_size)
        out = []
        for d in range(dims):
            rows = [start + d * tokens + s // patch_size for s in range(horizon)]
            cols = [s % patch_size for s in range(horizon)]

            def at(x):
                return x[0, rows, cols].double().tolist()

            mixture = distr.base_dist
            student, normal, negbin, lognormal = mixture.components
            params = {
                "weights": mixture.weights.probs[0, rows, cols].double().tolist(),
                "student_t": {"df": at(student.df), "loc": at(student.loc), "scale": at(student.scale)},
                "normal": {"loc": at(normal.loc)},
                "negative_binomial": {"total_count": at(negbin.total_count), "logits": at(negbin.logits)},
                "log_normal": {"loc": at(lognormal.loc), "scale": at(lognormal.scale)},
            }
            samples = drawn[:, 0, rows, cols].double().numpy()
            out.append({"quantiles": np.quantile(samples, levels, axis=0).tolist(), "mean": samples.mean(axis=0).tolist(),
                        "loc": float(distr.loc[0, rows[0], 0]), "scale": float(distr.scale[0, rows[0], 0]), "params": params})
        return out

    return forecast


def mixture_params(distr, rows, cols=None):
    """The mixture parameters after the domain maps at rows (and columns, or every column of the rows) of batch 0."""
    def at(x):
        return (x[0, rows, cols] if cols is not None else x[0, rows]).double().tolist()

    mixture = distr.base_dist
    student, normal, negbin, lognormal = mixture.components
    return {
        "weights": at(mixture.weights.probs),
        "student_t": {"df": at(student.df), "loc": at(student.loc), "scale": at(student.scale)},
        "normal": {"loc": at(normal.loc)},
        "negative_binomial": {"total_count": at(negbin.total_count), "logits": at(negbin.logits)},
        "log_normal": {"loc": at(lognormal.loc), "scale": at(lognormal.scale)},
    }


def moirai_moe_multivariate(path):
    """Moirai-MoE with target_dim / feat_dynamic_real / past_feat_dynamic_real (#218): per forecast patch j and target d the distribution of the
    target's next patch after a fixed fed path (every target fed its Student-t locations, as moirai_moe), plus MOE_SAMPLES seeded forward() paths."""
    from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
    module = MoiraiMoEModule.from_pretrained(path).eval()
    ps = 16

    def forecast(targets, covariates, horizon, levels):
        inputs, context, known, past = tensors(targets, covariates, horizon)
        dims = len(targets)
        model = MoiraiMoEForecast(module=module, prediction_length=horizon, context_length=context, patch_size=ps, num_samples=MOE_SAMPLES,
                                  target_dim=dims, feat_dynamic_real_dim=known, past_feat_dynamic_real_dim=past).eval()
        steps = [[] for _ in range(dims)]
        with torch.no_grad():
            target, observed_mask, sample_id, time_id, variate_id, prediction_mask = model._convert(ps, **inputs)
            ctx = model.context_token_length(ps)
            tokens = model.prediction_token_length(ps)
            for j in range(tokens):
                distr = model.module(target, observed_mask, sample_id, time_id, variate_id, prediction_mask, torch.ones_like(time_id) * ps)
                feeds = []
                for d in range(dims):
                    row = d * ctx + ctx - 1 if j == 0 else dims * ctx + d * tokens + j - 1
                    student = distr.base_dist.components[0]
                    feed = (student.loc[0, row] * distr.scale[0, row, 0] + distr.loc[0, row, 0]).float()
                    steps[d].append({"loc": float(distr.loc[0, row, 0]), "scale": float(distr.scale[0, row, 0]), "params": mixture_params(distr, row),
                                     "feed": feed.double().tolist()})
                    feeds.append((dims * ctx + d * tokens + j, feed))
                for row, feed in feeds:
                    target[0, row] = feed
                    prediction_mask[0, row] = False
            torch.manual_seed(0)
            samples = model(**inputs).double().numpy()[0]   # [samples, horizon(, targets)]
        if samples.ndim == 2:
            samples = samples[:, :, None]
        return [{"quantiles": np.quantile(samples[:, :, d], levels, axis=0).tolist(), "mean": samples[:, :, d].mean(axis=0).tolist(),
                 "steps": steps[d], "patch_size": ps} for d in range(dims)]

    return forecast


def moirai1_auto_multivariate(path):
    """MoiraiForecast(patch_size="auto") on multivariate requests (#218): per patch size MoiraiForecast._val_loss as forward() feeds it, with
    context_length = len(history) - horizon so the validation window is the whole history (no gluonts padding; cases with a history not longer than the
    horizon are skipped), then the distribution of the chosen size on the whole history as moirai1_multivariate (no samples)."""
    from uni2ts.model.moirai import MoiraiForecast, MoiraiModule
    module = MoiraiModule.from_pretrained(path).eval()

    def forecast(targets, covariates, horizon, levels):
        inputs, context, known, past = tensors(targets, covariates, horizon)
        dims = len(targets)
        validation = MoiraiForecast(module=module, prediction_length=horizon, context_length=context - horizon, patch_size="auto", num_samples=100,
                                    target_dim=dims, feat_dynamic_real_dim=known, past_feat_dynamic_real_dim=past).eval()
        assert validation.past_length == context
        val_inputs = {"target": inputs["past_target"], "observed_target": inputs["past_observed_target"], "is_pad": inputs["past_is_pad"]}
        if known:
            val_inputs["feat_dynamic_real"] = inputs["feat_dynamic_real"][:, :context]
            val_inputs["observed_feat_dynamic_real"] = inputs["observed_feat_dynamic_real"][:, :context]
        if past:
            val_inputs["past_feat_dynamic_real"] = inputs["past_feat_dynamic_real"][:, :context - horizon]
            val_inputs["past_observed_feat_dynamic_real"] = inputs["past_observed_feat_dynamic_real"][:, :context - horizon]
        with torch.no_grad():
            losses = torch.stack([validation._val_loss(patch_size=ps, **val_inputs) for ps in module.patch_sizes])
            best = int(module.patch_sizes[int(losses.argmin(dim=0)[0])])
            model = MoiraiForecast(module=module, prediction_length=horizon, context_length=context, patch_size=best, num_samples=100,
                                   target_dim=dims, feat_dynamic_real_dim=known, past_feat_dynamic_real_dim=past).eval()
            distr = model._get_distr(best, **inputs)
        start = dims * model.context_token_length(best)
        tokens = model.prediction_token_length(best)
        out = []
        for d in range(dims):
            rows = [start + d * tokens + s // best for s in range(horizon)]
            cols = [s % best for s in range(horizon)]
            out.append({"loc": float(distr.loc[0, rows[0], 0]), "scale": float(distr.scale[0, rows[0], 0]), "params": mixture_params(distr, rows, cols)})
        return {"val_loss": losses[:, 0].double().tolist(), "patch_size": best, "distributions": out}

    return forecast


def main_multivariate(names, auto=False):
    for name in names:
        path = ROOT + "/" + name
        with open(path + "/config.json") as f:
            config = json.load(f)
        if auto:
            forecast = moirai1_auto_multivariate(path)
        else:
            forecast = (moirai2_multivariate(path) if "quantile_levels" in config else moirai_moe_multivariate(path) if is_moe(path)
                        else moirai1_multivariate(path))
        out = []
        for case, targets, covariates, horizon in multivariate_cases():
            if auto:
                if len(targets[0]) <= horizon:
                    continue
                entry = forecast(targets, covariates, horizon, LEVELS)
                out.append({
                    "name": case,
                    "targets": [values(x) for x in targets],
                    "covariates": [{"name": n, "history": values(h), "future": None if f is None else values(f)} for n, h, f in covariates],
                    "horizon": horizon,
                    "levels": LEVELS,
                    **entry,
                })
                print(name, case, "ok", flush=True)
                continue
            forecasts = forecast(targets, covariates, horizon, LEVELS)
            out.append({
                "name": case,
                "targets": [values(x) for x in targets],
                "covariates": [{"name": n, "history": values(h), "future": None if f is None else values(f)} for n, h, f in covariates],
                "horizon": horizon,
                "levels": LEVELS,
                "forecasts": forecasts,
                "history": values(targets[0]),
                "quantiles": forecasts[0]["quantiles"],
                "mean": forecasts[0]["mean"],
            })
            print(name, case, "ok", flush=True)
        with open(f"{ROOT}/refs/{name}{'-auto' if auto else ''}-multivariate.json", "w") as f:
            json.dump({"model": name, "cases": out}, f)
        print(name, "ok")


def main():
    torch.set_num_threads(8)
    os.makedirs(ROOT + "/refs", exist_ok=True)
    if "--multivariate" in sys.argv[1:]:
        main_multivariate([a for a in sys.argv[1:] if a not in ("--multivariate", "--auto")], auto="--auto" in sys.argv[1:])
        return
    auto = "--auto" in sys.argv[1:]
    for name in [a for a in sys.argv[1:] if a != "--auto"]:
        path = ROOT + "/" + name
        with open(path + "/config.json") as f:
            config = json.load(f)
        forecast = (moirai1_auto(path) if auto else moirai2(path) if "quantile_levels" in config else moirai_moe(path) if is_moe(path)
                    else moirai1(path))
        out = []
        for case, history, horizon in cases():
            levels = [0.05, 0.25, 0.5, 0.75, 0.95] if case == "interpolated_levels" else LEVELS
            entry = {
                "name": case,
                "history": [None if math.isnan(v) else float(v) for v in history],
                "horizon": horizon,
                "levels": levels,
            }
            entry.update(forecast(history, horizon, levels))
            out.append(entry)
            print(name, case, "ok", flush=True)
        with open(f"{ROOT}/refs/{name}{'-auto' if auto else ''}.json", "w") as f:
            json.dump({"model": name, "cases": out}, f)
        print(name, "ok")


if __name__ == "__main__":
    main()
