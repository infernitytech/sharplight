using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TimeSeries;

/// <summary>
/// The built-in <see cref="ITimeSeriesForecaster"/> over the masked-encoder form of <see cref="TimeSeriesGraphs"/> (Moirai 1.x), following uni2ts'
/// <c>MoiraiForecast</c> at a fixed patch size: one bidirectional pass over the context patches and the masked patches of the whole horizon (up to
/// <see cref="TimeSeriesGraphs.MaxHorizonKey"/> steps; <see cref="DefaultHorizon"/> is only the default horizon) gives a mixture distribution per step,
/// from which <see cref="TimeSeriesForecastOptions.SampleCount"/> values are drawn; the quantiles are the samples' empirical quantiles, the mean their mean.
/// Missing values are 0 with a false observation flag, as uni2ts' gluonts pipeline passes them; the patch size comes from
/// <see cref="TimeSeriesForecastOptions.PatchSize"/> (default <see cref="TimeSeriesGraphs.PatchSizeKey"/>), each size compiling its graph on first use.
/// <see cref="TimeSeriesForecastOptions.AutoPatchSize"/> follows uni2ts' <c>patch_size="auto"</c>: every patch size forecasts the history's last horizon
/// from the steps before it, and the one whose mixture gives those held-out values the lowest mean negative log density forecasts the request.
/// Multivariate requests (several targets, covariates) pack every series as a variate of one pass (<see cref="MoiraiVariates"/>, the graph built for
/// <see cref="TimeSeriesGraphs.VariateColumnsDimension"/>): the targets' horizon rows hold the mask embedding, a known-future covariate's horizon rows its
/// values; each target is sampled from its own mixtures. <see cref="TimeSeriesForecastOptions.AutoPatchSize"/> holds the request's last horizon out as
/// for one series (every series' history up to there is the context, a known-future covariate's held-out steps its horizon values) and takes the sum of
/// the targets' mean negative log densities as the loss (uni2ts' <c>SampleNLLLoss</c> averages per variate and sums them); it needs a history longer
/// than the horizon.
/// </summary>
internal sealed class MaskedEncoderForecasterClient : ITimeSeriesForecaster
{
    private static readonly float[] s_levels = [0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f];
    private readonly TaskModel _model;
    private readonly Dictionary<int, CompiledModel> _compiled = [];
    private readonly Dictionary<(int PatchSize, int Columns), (CompiledModel Compiled, long Rows)> _multivariate = [];
    private readonly int[] _patchSizes;
    private readonly int _defaultPatchSize;
    private readonly int _maxHorizon;
    private readonly int _defaultSamples;
    private readonly MixtureDistribution _mixture;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public MaskedEncoderForecasterClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Component(ModelComponentRoles.Encoder);
        ContextLength = component.ConfigValue(TimeSeriesGraphs.ContextLengthKey, 0);
        DefaultHorizon = component.ConfigValue(TimeSeriesGraphs.PredictionLengthKey, 64);
        _defaultPatchSize = component.ConfigValue(TimeSeriesGraphs.PatchSizeKey, 32);
        _patchSizes = [.. component.ConfigValue(TimeSeriesGraphs.PatchSizesKey, "").Split(',', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse)];
        _maxHorizon = component.ConfigValue(TimeSeriesGraphs.MaxHorizonKey, 2048);
        _defaultSamples = component.ConfigValue(TimeSeriesGraphs.SampleCountKey, 100);
        _mixture = new MixtureDistribution(component.ConfigValue(TimeSeriesGraphs.ComponentsKey, ""));
        Compiled(_defaultPatchSize, CancellationToken.None);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int ContextLength { get; }

    public int DefaultHorizon { get; }

    public IReadOnlyList<float> QuantileLevels => s_levels;

    /// <summary>The patch sizes the model was trained with (<see cref="TimeSeriesForecastOptions.PatchSize"/>).</summary>
    public IReadOnlyList<int> PatchSizes => _patchSizes;

    /// <summary>Moirai forecasts several targets jointly and uses covariates (past-only and known-future).</summary>
    public bool SupportsCovariates => true;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    private Task<TimeSeriesForecast> ForecastOneAsync(ReadOnlyMemory<float> history, TimeSeriesForecastOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TimeSeriesHistory.Validate(history.Span);
        int horizon = CheckHorizon(options?.Horizon ?? DefaultHorizon);
        int samples = options?.SampleCount ?? _defaultSamples;
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 1, nameof(options));
        int patchSize = CheckPatchSize(options?.PatchSize);
        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, s_levels);
        var random = options?.Seed is { } seed ? new Random(Seeds.ToInt32(seed)) : new Random();
        var context = history.ToArray();
        return BackgroundCompute.RunAsync(_gate, () => Forecast(context, horizon, patchSize, samples, new VariateSampler(random), levels, cancellationToken), cancellationToken);
    }

    public async Task<TimeSeriesForecastResult> ForecastAsync(TimeSeriesForecastRequest request, TimeSeriesForecastOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        int horizon = CheckHorizon(TimeSeriesHistory.Horizon(request, options, DefaultHorizon));
        TimeSeriesHistory.Validate(request, horizon);
        if (request.Targets.Count == 1 && request.Covariates.Count == 0)
        {
            return new TimeSeriesForecastResult([await ForecastOneAsync(request.Targets[0], (options ?? new()) with { Horizon = horizon }, cancellationToken).ConfigureAwait(false)]);
        }

        int samples = options?.SampleCount ?? _defaultSamples;
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 1, nameof(options));
        int patchSize = CheckMultivariatePatchSize(request, horizon, options?.PatchSize);
        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, s_levels);
        var sampler = new VariateSampler(options?.Seed is { } seed ? new Random(Seeds.ToInt32(seed)) : new Random());
        return await BackgroundCompute.RunAsync(_gate, () =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            int size = patchSize == TimeSeriesForecastOptions.AutoPatchSize ? AutoPatchSize(request, horizon, cancellationToken) : patchSize;
            var distributions = Pass(MoiraiVariates.Create(request, ContextLength, horizon, size), horizon, cancellationToken);
            return new TimeSeriesForecastResult([.. distributions.Select(d => Sample(d.Loc, d.Scale, d.Parameters, horizon, samples, sampler, levels))]);
        }, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>The predictive distribution of every step of every target of a multivariate request (for parity tests), as <see cref="DistributionAsync(float[], int, int?)"/>.</summary>
    internal Task<(float Loc, float Scale, double[][] Parameters)[]> DistributionAsync(TimeSeriesForecastRequest request, int horizon, int? patchSize = null)
    {
        CheckHorizon(horizon);
        TimeSeriesHistory.Validate(request, horizon);
        int size = CheckMultivariatePatchSize(request, horizon, patchSize);
        return BackgroundCompute.RunAsync(_gate, () => Pass(MoiraiVariates.Create(request, ContextLength, horizon,
            size == TimeSeriesForecastOptions.AutoPatchSize ? AutoPatchSize(request, horizon, CancellationToken.None) : size), horizon, CancellationToken.None),
            CancellationToken.None);
    }

    /// <summary>The validation losses and the automatic patch size of a multivariate request (for parity tests), as <see cref="ValidationLossesAsync(float[], int)"/>.</summary>
    internal Task<(double[] Losses, int PatchSize)> ValidationLossesAsync(TimeSeriesForecastRequest request, int horizon)
    {
        CheckHorizon(horizon);
        TimeSeriesHistory.Validate(request, horizon);
        CheckMultivariatePatchSize(request, horizon, TimeSeriesForecastOptions.AutoPatchSize);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var losses = _patchSizes.Select(ps => ValidationLoss(request, horizon, ps, CancellationToken.None)).ToArray();
            return (losses, AutoPatchSize(request, horizon, CancellationToken.None));
        }, CancellationToken.None);
    }

    /// <summary>
    /// The predictive distribution of every step (for parity tests): the scaler's loc and scale and per step the mapped mixture parameters (layout of
    /// <see cref="MixtureDistribution.Map"/>) of the scaled series.
    /// </summary>
    internal Task<(float Loc, float Scale, double[][] Parameters)> DistributionAsync(float[] history, int horizon, int? patchSize = null)
    {
        TimeSeriesHistory.Validate(history);
        int size = CheckPatchSize(patchSize);
        CheckHorizon(horizon);
        return BackgroundCompute.RunAsync(_gate, () => Distribution(history, horizon,
            size == TimeSeriesForecastOptions.AutoPatchSize ? AutoPatchSize(history, horizon, CancellationToken.None) : size, CancellationToken.None), CancellationToken.None);
    }

    /// <summary>
    /// The validation loss of every patch size (<see cref="PatchSizes"/> order) and the patch size <see cref="TimeSeriesForecastOptions.AutoPatchSize"/>
    /// picks for this history and horizon (for parity tests).
    /// </summary>
    internal Task<(double[] Losses, int PatchSize)> ValidationLossesAsync(float[] history, int horizon)
    {
        TimeSeriesHistory.Validate(history);
        CheckHorizon(horizon);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var losses = _patchSizes.Select(ps => ValidationLoss(history, horizon, ps, CancellationToken.None)).ToArray();
            return (losses, AutoPatchSize(history, horizon, CancellationToken.None));
        }, CancellationToken.None);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (var compiled in _compiled.Values)
        {
            compiled.Dispose();
        }

        foreach (var (compiled, _) in _multivariate.Values)
        {
            compiled.Dispose();
        }

        _gate.Dispose();
    }

    private int CheckHorizon(int horizon)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(horizon, 1, "options");
        if (horizon > _maxHorizon)
        {
            throw new ArgumentOutOfRangeException("options", $"The horizon {horizon} exceeds the model's longest horizon {_maxHorizon}.");
        }

        return horizon;
    }

    private int CheckPatchSize(int? patchSize)
    {
        int size = patchSize ?? _defaultPatchSize;
        if (size != TimeSeriesForecastOptions.AutoPatchSize && !_patchSizes.Contains(size))
        {
            throw new ArgumentOutOfRangeException("options", $"Patch size {size} is not one of the model's ({string.Join(", ", _patchSizes)}) or {TimeSeriesForecastOptions.AutoPatchSize} (auto).");
        }

        return size;
    }

    private int CheckMultivariatePatchSize(TimeSeriesForecastRequest request, int horizon, int? patchSize)
    {
        int size = CheckPatchSize(patchSize);
        if (size == TimeSeriesForecastOptions.AutoPatchSize && request.Targets[0].Length <= horizon)
        {
            throw new ArgumentException(
                $"The automatic patch size of a multivariate request holds the last {horizon} steps out for validation and needs a longer history ({request.Targets[0].Length} steps); pass a patch size.",
                nameof(request));
        }

        return size;
    }

    private CompiledModel Compiled(int patchSize, CancellationToken cancellationToken)
    {
        if (!_compiled.TryGetValue(patchSize, out var compiled))
        {
            compiled = _model.CompileComponent(ModelComponentRoles.Encoder, TimeSeriesGraphs.MaskedEncoderGraph(patchSize), null, cancellationToken: cancellationToken);
            _compiled[patchSize] = compiled;
        }

        return compiled;
    }

    private TimeSeriesForecast Forecast(float[] history, int horizon, int patchSize, int sampleCount, VariateSampler sampler, IReadOnlyList<float> levels,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (patchSize == TimeSeriesForecastOptions.AutoPatchSize)
        {
            patchSize = AutoPatchSize(history, horizon, cancellationToken);
        }

        var (loc, scale, parameters) = Distribution(history, horizon, patchSize, cancellationToken);
        return Sample(loc, scale, parameters, horizon, sampleCount, sampler, levels);
    }

    // Draws sampleCount values per step from the mixtures; the quantiles are the samples' empirical quantiles, the mean their mean.
    private TimeSeriesForecast Sample(float loc, float scale, double[][] parameters, int horizon, int sampleCount, VariateSampler sampler, IReadOnlyList<float> levels)
    {
        var quantiles = new float[levels.Count][];
        for (int l = 0; l < levels.Count; l++)
        {
            quantiles[l] = new float[horizon];
        }

        var mean = new float[horizon];
        var column = new float[sampleCount];
        for (int t = 0; t < horizon; t++)
        {
            double sum = 0;
            for (int s = 0; s < sampleCount; s++)
            {
                // uni2ts' AffineTransformed: the scaled draw · scale + loc, in float.
                column[s] = ((float)_mixture.Sample(parameters[t], sampler) * scale) + loc;
                sum += column[s];
            }

            mean[t] = (float)(sum / sampleCount);
            Array.Sort(column);
            for (int l = 0; l < levels.Count; l++)
            {
                quantiles[l][t] = TimeSeriesQuantiles.Of(column, levels[l]);
            }
        }

        return new TimeSeriesForecast(levels, quantiles, mean);
    }

    private (float Loc, float Scale, double[][] Parameters) Distribution(float[] history, int horizon, int ps, CancellationToken cancellationToken)
    {
        var window = history.Length <= ContextLength ? history : history[^ContextLength..];
        return Pass(window, horizon, 0, ps, cancellationToken);
    }

    /// <summary>
    /// uni2ts' validation loss of patch size <paramref name="ps"/> (<c>MoiraiForecast._val_loss</c> with <c>SampleNLLLoss</c>): the history's last
    /// <see cref="ContextLength"/> + <paramref name="horizon"/> steps (left-padded when shorter), the first <see cref="ContextLength"/> as the context
    /// and the last <paramref name="horizon"/> as held-out targets; the mean negative log density of the observed targets under the predicted mixture
    /// (in the series' own scale), 0 when no target is observed.
    /// </summary>
    private double ValidationLoss(float[] history, int horizon, int ps, CancellationToken cancellationToken)
    {
        int end = Math.Max(0, history.Length - horizon);
        var context = history[Math.Max(0, end - ContextLength)..end];
        int padding = Math.Max(0, horizon - history.Length);
        var (loc, scale, parameters) = Pass(context, horizon, padding / ps, ps, cancellationToken);
        double logScale = Math.Log(scale);
        double sum = 0;
        int count = 0;
        for (int t = padding; t < horizon; t++)
        {
            float target = history[history.Length - horizon + t];
            if (float.IsNaN(target))
            {
                continue;
            }

            // AffineTransformed.log_prob: the base density at (y − loc) / scale (in float, as torch's inverse transform) less log scale.
            sum -= _mixture.LogProb(parameters[t - (padding / ps * ps)], (target - loc) / scale) - logScale;
            count++;
        }

        return count == 0 ? 0 : sum / count;
    }

    /// <summary>
    /// The multivariate validation loss of patch size <paramref name="ps"/> (<c>MoiraiForecast._val_loss</c> with several targets and covariates): the
    /// request without its last <paramref name="horizon"/> steps as the context (a known-future covariate's held-out steps as its horizon values), the
    /// held-out targets scored as for one series; <c>SampleNLLLoss</c> averages per variate, so the loss is the sum of the targets' mean negative log
    /// densities (a target without an observed held-out value adds 0).
    /// </summary>
    private double ValidationLoss(TimeSeriesForecastRequest request, int horizon, int ps, CancellationToken cancellationToken)
    {
        int end = request.Targets[0].Length - horizon;
        var validation = new TimeSeriesForecastRequest
        {
            Targets = [.. request.Targets.Select(t => t[..end])],
            Covariates = [.. request.Covariates.Select(c => c with { History = c.History[..end], Future = c.Future.IsEmpty ? default : c.History[end..] })],
        };
        var distributions = Pass(MoiraiVariates.Create(validation, ContextLength, horizon, ps), horizon, cancellationToken);
        double total = 0;
        for (int d = 0; d < distributions.Length; d++)
        {
            var (loc, scale, parameters) = distributions[d];
            var held = request.Targets[d].Span[end..];
            double logScale = Math.Log(scale);
            double sum = 0;
            int count = 0;
            for (int t = 0; t < horizon; t++)
            {
                if (float.IsNaN(held[t]))
                {
                    continue;
                }

                sum -= _mixture.LogProb(parameters[t], (held[t] - loc) / scale) - logScale;
                count++;
            }

            total += count == 0 ? 0 : sum / count;
        }

        return total;
    }

    /// <summary>The multivariate counterpart of <see cref="AutoPatchSize(float[], int, CancellationToken)"/>.</summary>
    private int AutoPatchSize(TimeSeriesForecastRequest request, int horizon, CancellationToken cancellationToken)
    {
        int best = _patchSizes[0];
        double bestLoss = double.PositiveInfinity;
        foreach (int ps in _patchSizes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            double loss = ValidationLoss(request, horizon, ps, cancellationToken);
            if (loss < bestLoss)
            {
                best = ps;
                bestLoss = loss;
            }
        }

        return best;
    }

    /// <summary>The patch size of the lowest validation loss (the first of equal ones, as torch's argmin), as uni2ts' <c>patch_size="auto"</c>.</summary>
    private int AutoPatchSize(float[] history, int horizon, CancellationToken cancellationToken)
    {
        int best = _patchSizes[0];
        double bestLoss = double.PositiveInfinity;
        foreach (int ps in _patchSizes)
        {
            cancellationToken.ThrowIfCancellationRequested();
            double loss = ValidationLoss(history, horizon, ps, cancellationToken);
            if (loss < bestLoss)
            {
                best = ps;
                bestLoss = loss;
            }
        }

        return best;
    }

    /// <summary>
    /// One pass of the masked encoder: the context patches of <paramref name="context"/> (left-padded to whole patches) and the masked horizon patches
    /// <paramref name="skip"/> ... ⌈<paramref name="horizon"/> / <paramref name="ps"/>⌉ − 1 (earlier horizon patches are pure padding, which uni2ts
    /// keeps apart as another sample; their time ids stay reserved). Returns the scaler's loc and scale and the mapped mixture parameters of the horizon
    /// steps from patch <paramref name="skip"/> on.
    /// </summary>
    private (float Loc, float Scale, double[][] Parameters) Pass(float[] context, int horizon, int skip, int ps, CancellationToken cancellationToken)
    {
        var compiled = Compiled(ps, cancellationToken);
        var (values, observed) = MoiraiPatches.Pad(context, ps);
        var (loc, scale) = MoiraiPatches.Scale(values, observed);
        var times = MoiraiPatches.TimeIds(observed, ps);
        int contextRows = times.Length;
        int firstFuture = (contextRows == 0 ? 0 : times[^1]) + 1;
        int future = ((horizon + ps - 1) / ps) - skip;
        int rows = contextRows + future;
        var patches = new float[rows * ps];
        var predict = new float[rows];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var read = new int[future];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < ps; c++)
            {
                patches[(r * ps) + c] = MoiraiPatches.Scaled(r < contextRows ? values[(r * ps) + c] : 0f, loc, scale);
            }

            predict[r] = r < contextRows ? 0f : 1f;
            positions[r] = r < contextRows ? times[r] : firstFuture + skip + (r - contextRows);
            spans[(2 * r) + 1] = rows;
            if (r >= contextRows)
            {
                read[r - contextRows] = r;
            }
        }

        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PatchesInput), patches);
        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PredictMaskInput), predict);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.PositionsInput), positions);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.SpansInput), spans);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.ReadRowsInput), read);
        var run = new RunParameters();
        run.Symbols[TimeSeriesGraphs.PatchSymbol] = rows;
        run.Symbols[TimeSeriesGraphs.ReadSymbol] = future;
        compiled.Run(run);
        int columns = _mixture.Columns;
        var output = new float[future * ps * columns];
        compiled.GetOutput<float>(TimeSeriesGraphs.DistributionOutput, output);
        var parameters = new double[horizon - (skip * ps)][];
        for (int t = 0; t < parameters.Length; t++)
        {
            parameters[t] = _mixture.Map(output.AsSpan(t * columns, columns));
        }

        return (loc, scale, parameters);
    }

    /// <summary>
    /// One pass of the masked encoder over a multivariate request, rows in uni2ts' order: the targets' context patches, the targets' horizon patches (mask
    /// embedding), the known-future covariates' context and horizon patches (their values), the past-only covariates' context patches; every row its
    /// variate's one-hot id, the attention over all rows. Returns per target the scaler's loc and scale and the mapped mixture parameters of every step.
    /// </summary>
    private (float Loc, float Scale, double[][] Parameters)[] Pass(MoiraiVariates m, int horizon, CancellationToken cancellationToken)
    {
        int ps = m.PatchSize;
        int context = m.ContextPatches;
        int future = m.FuturePatches;
        var layout = new List<(int Variate, bool Future)>();
        for (int d = 0; d < m.Targets; d++)
        {
            layout.Add((d, false));
        }

        for (int d = 0; d < m.Targets; d++)
        {
            layout.Add((d, true));
        }

        for (int k = 0; k < m.Known; k++)
        {
            layout.Add((m.Targets + k, false));
            layout.Add((m.Targets + k, true));
        }

        for (int q = 0; q < m.Past; q++)
        {
            layout.Add((m.Targets + m.Known + q, false));
        }

        int rows = layout.Sum(l => l.Future ? future : context);
        int reads = m.Targets * future;
        var compiled = MultivariateCompiled(ps, m.Columns, rows, reads, cancellationToken);
        var patches = new float[rows * ps];
        var predict = new float[rows];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var oneHot = new float[rows * m.Columns];
        var read = new int[reads];
        int row = 0;
        foreach (var (variate, isFuture) in layout)
        {
            var (loc, scale) = m.Scales[variate];
            bool target = variate < m.Targets;
            for (int j = 0; j < (isFuture ? future : context); j++, row++)
            {
                for (int c = 0; c < ps; c++)
                {
                    float value = !isFuture ? m.Values[variate][(j * ps) + c] : target ? 0f : m.Future[variate - m.Targets][(j * ps) + c];
                    patches[(row * ps) + c] = MoiraiPatches.Scaled(value, loc, scale);
                }

                predict[row] = isFuture && target ? 1f : 0f;
                positions[row] = isFuture ? m.FirstFutureTime + j : m.Times[j];
                spans[(2 * row) + 1] = rows;
                m.OneHot(oneHot, row, variate);
                if (isFuture && target)
                {
                    read[(variate * future) + j] = row;
                }
            }
        }

        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PatchesInput), patches);
        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PredictMaskInput), predict);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.PositionsInput), positions);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.SpansInput), spans);
        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.VariatesInput), oneHot);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.ReadRowsInput), read);
        var run = new RunParameters();
        run.Symbols[TimeSeriesGraphs.PatchSymbol] = rows;
        run.Symbols[TimeSeriesGraphs.ReadSymbol] = reads;
        compiled.Run(run);
        int columns = _mixture.Columns;
        var output = new float[reads * ps * columns];
        compiled.GetOutput<float>(TimeSeriesGraphs.DistributionOutput, output);
        var result = new (float, float, double[][])[m.Targets];
        for (int d = 0; d < m.Targets; d++)
        {
            var parameters = new double[horizon][];
            for (int t = 0; t < horizon; t++)
            {
                parameters[t] = _mixture.Map(output.AsSpan(((d * future * ps) + t) * columns, columns));
            }

            result[d] = (m.Scales[d].Loc, m.Scales[d].Scale, parameters);
        }

        return result;
    }

    // The multivariate graph of a patch size and variate column count, compiled for at least `rows` patch rows (recompiled, with the bound doubled, when a
    // request needs more).
    private CompiledModel MultivariateCompiled(int patchSize, int columns, int rows, int reads, CancellationToken cancellationToken)
    {
        long bound = Math.Max(rows, reads);
        if (_multivariate.TryGetValue((patchSize, columns), out var entry))
        {
            if (entry.Rows >= bound)
            {
                return entry.Compiled;
            }

            entry.Compiled.Dispose();
            bound = Math.Max(bound, 2 * entry.Rows);
        }

        bound = Math.Max(bound, 256);
        var bounds = new Dictionary<string, long> { [TimeSeriesGraphs.PatchSymbol] = bound, [TimeSeriesGraphs.ReadSymbol] = bound };
        var compiled = _model.CompileComponent(ModelComponentRoles.Encoder, TimeSeriesGraphs.MaskedEncoderGraph(patchSize), bounds,
            new Dictionary<string, long> { [TimeSeriesGraphs.VariateColumnsDimension] = columns }, cancellationToken);
        _multivariate[(patchSize, columns)] = (compiled, bound);
        return compiled;
    }

    private static Graph.Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);
}
