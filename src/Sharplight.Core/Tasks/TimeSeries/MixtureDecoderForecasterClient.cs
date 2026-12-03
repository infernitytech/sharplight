using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TimeSeries;

/// <summary>
/// The built-in <see cref="ITimeSeriesForecaster"/> over the mixture-decoder form of <see cref="TimeSeriesGraphs"/> (Moirai-MoE), following uni2ts'
/// <c>MoiraiMoEForecast</c>: the context patches run causally in time, and the last row's mixture is the next patch. Every one of the
/// <see cref="TimeSeriesForecastOptions.SampleCount"/> sample paths draws that patch, appends it to its own context (re-scaled with the drawn values,
/// as the module's scaler counts them as observed) and predicts the next, until the horizon is covered; up to <see cref="MaxPathsPerPass"/> paths
/// run packed in one pass. The quantiles are the paths' empirical quantiles, the mean their mean. Missing values are 0 with a false observation flag.
/// Multivariate requests (several targets, covariates; uni2ts' <c>target_dim</c>, <c>feat_dynamic_real</c>, <c>past_feat_dynamic_real</c>) pack every series
/// as a variate (<see cref="MoiraiVariates"/>, the graph built for <see cref="TimeSeriesGraphs.VariateColumnsDimension"/>), the rows of a path ordered by time
/// id so that the attention causal in time across variates is a span per row (as <see cref="QuantileDecoderForecasterClient"/>): the last row of every
/// target gives its next patch, every path draws all targets' next patches and feeds them back together, and a known-future covariate's horizon rows join
/// a pass once the fed rows reach their time.
/// </summary>
internal sealed class MixtureDecoderForecasterClient : ITimeSeriesForecaster
{
    /// <summary>The sample paths one pass runs (the graph's row bound is this many full sequences).</summary>
    public const int MaxPathsPerPass = 100;

    private static readonly float[] s_levels = [0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f];
    private readonly CompiledModel _compiled;
    private readonly TaskModel _model;
    private readonly int _patchSize;
    private readonly int _maxHorizon;
    private readonly int _defaultSamples;
    private readonly MixtureDistribution _mixture;
    private readonly long _rowBudget;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Dictionary<int, (CompiledModel Compiled, long Rows)> _multivariate = [];
    private bool _disposed;

    public MixtureDecoderForecasterClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Component(ModelComponentRoles.Decoder);
        ContextLength = component.ConfigValue(TimeSeriesGraphs.ContextLengthKey, 0);
        DefaultHorizon = component.ConfigValue(TimeSeriesGraphs.PredictionLengthKey, 64);
        _patchSize = component.ConfigValue(TimeSeriesGraphs.PatchSizeKey, 16);
        _maxHorizon = component.ConfigValue(TimeSeriesGraphs.MaxHorizonKey, 2048);
        _defaultSamples = component.ConfigValue(TimeSeriesGraphs.SampleCountKey, 100);
        _mixture = new MixtureDistribution(component.ConfigValue(TimeSeriesGraphs.ComponentsKey, ""));
        _rowBudget = component.SymbolBounds.GetValueOrDefault(TimeSeriesGraphs.PatchSymbol, 0);
        _compiled = model.CompileComponent(ModelComponentRoles.Decoder, TimeSeriesGraphs.MixtureDecoderGraph);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int ContextLength { get; }

    public int DefaultHorizon { get; }

    public IReadOnlyList<float> QuantileLevels => s_levels;

    /// <summary>Moirai-MoE forecasts several targets jointly and uses covariates (past-only and known-future).</summary>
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
        CheckPatchSize(options?.PatchSize);
        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, s_levels);
        var random = options?.Seed is { } seed ? new Random(Seeds.ToInt32(seed)) : new Random();
        var context = history.ToArray();
        return BackgroundCompute.RunAsync(_gate, () => Forecast(context, horizon, samples, new VariateSampler(random), levels, cancellationToken), cancellationToken);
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
        CheckPatchSize(options?.PatchSize);
        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, s_levels);
        var sampler = new VariateSampler(options?.Seed is { } seed ? new Random(Seeds.ToInt32(seed)) : new Random());
        var variates = MoiraiVariates.Create(request, ContextLength, horizon, _patchSize);
        return await BackgroundCompute.RunAsync(_gate, () => Forecast(variates, horizon, samples, sampler, levels, cancellationToken), cancellationToken)
            .ConfigureAwait(false);
    }

    /// <summary>
    /// The multivariate counterpart of <see cref="StepDistributionAsync(float[], float[])"/> (for parity tests): the distribution of every target's patch
    /// after the context and the fed patches <paramref name="fed"/> (per target, whole patches in the series' scale, the same count for every target).
    /// </summary>
    internal Task<(float Loc, float Scale, double[][] Parameters)[]> StepDistributionAsync(TimeSeriesForecastRequest request, int horizon, float[][] fed)
    {
        CheckHorizon(horizon);
        TimeSeriesHistory.Validate(request, horizon);
        if (fed.Length != request.Targets.Count || fed.Any(f => f.Length != fed[0].Length || f.Length % _patchSize != 0))
        {
            throw new ArgumentException($"Every target needs the same whole patches of {_patchSize} fed values.", nameof(fed));
        }

        var variates = MoiraiVariates.Create(request, ContextLength, horizon, _patchSize);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (scales, parameters) = Pass(variates, [fed], fed[0].Length / _patchSize, CancellationToken.None);
            return parameters[0].Select((p, d) => (scales[0][d].Loc, scales[0][d].Scale, p)).ToArray();
        }, CancellationToken.None);
    }

    /// <summary>
    /// The predictive distribution of the patch after the context and the fed patches <paramref name="fed"/> (whole patches, in the series' scale; for
    /// parity tests): that pass's scaler loc and scale and per step of the patch the mapped mixture parameters (layout of <see cref="MixtureDistribution.Map"/>).
    /// </summary>
    internal Task<(float Loc, float Scale, double[][] Parameters)> StepDistributionAsync(float[] history, float[] fed)
    {
        TimeSeriesHistory.Validate(history);
        if (fed.Length % _patchSize != 0)
        {
            throw new ArgumentException($"The fed values must be whole patches of {_patchSize}.", nameof(fed));
        }

        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var context = new PaddedContext(Window(history), _patchSize);
            var (scales, parameters) = Pass(context, [fed], fed.Length / _patchSize);
            return (scales[0].Loc, scales[0].Scale, parameters[0]);
        }, CancellationToken.None);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _compiled.Dispose();
        foreach (var (compiled, _) in _multivariate.Values)
        {
            compiled.Dispose();
        }

        _gate.Dispose();
    }

    private float[] Window(float[] history) => history.Length <= ContextLength ? history : history[^ContextLength..];

    private int CheckHorizon(int horizon)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(horizon, 1, "options");
        if (horizon > _maxHorizon)
        {
            throw new ArgumentOutOfRangeException("options", $"The horizon {horizon} exceeds the model's longest horizon {_maxHorizon}.");
        }

        return horizon;
    }

    // The model has one patch size; AutoPatchSize picks it.
    private void CheckPatchSize(int? size)
    {
        if (size is int ps && ps != _patchSize && ps != TimeSeriesForecastOptions.AutoPatchSize)
        {
            throw new ArgumentOutOfRangeException("options", $"Patch size {ps} is not the model's ({_patchSize}).");
        }
    }

    private TimeSeriesForecast Forecast(float[] history, int horizon, int sampleCount, VariateSampler sampler, IReadOnlyList<float> levels,
        CancellationToken cancellationToken)
    {
        int ps = _patchSize;
        int patches = (horizon + ps - 1) / ps;
        var context = new PaddedContext(Window(history), ps);
        var paths = new float[sampleCount][];
        for (int s = 0; s < sampleCount; s++)
        {
            paths[s] = new float[patches * ps];
        }

        for (int j = 0; j < patches; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (j == 0)
            {
                // Every path starts from the same context: one pass, sampled per path.
                var (scales, parameters) = Pass(context, [paths[0]], 0);
                for (int s = 0; s < sampleCount; s++)
                {
                    Draw(paths[s], 0, scales[0], parameters[0], sampler);
                }

                continue;
            }

            for (int first = 0; first < sampleCount; first += MaxPathsPerPass)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var group = paths[first..Math.Min(sampleCount, first + MaxPathsPerPass)];
                var (scales, parameters) = Pass(context, group, j);
                for (int s = 0; s < group.Length; s++)
                {
                    Draw(group[s], j, scales[s], parameters[s], sampler);
                }
            }
        }

        return Summarize(paths, horizon, levels);
    }

    // The paths' empirical quantiles and mean per step.
    private static TimeSeriesForecast Summarize(float[][] paths, int horizon, IReadOnlyList<float> levels)
    {
        int sampleCount = paths.Length;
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
                column[s] = paths[s][t];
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

    // Draws patch j of a path: uni2ts' AffineTransformed sample, the scaled draw · scale + loc, in float.
    private void Draw(float[] path, int j, (float Loc, float Scale) scale, double[][] parameters, VariateSampler sampler)
    {
        for (int c = 0; c < _patchSize; c++)
        {
            path[(j * _patchSize) + c] = ((float)_mixture.Sample(parameters[c], sampler) * scale.Scale) + scale.Loc;
        }
    }

    /// <summary>
    /// One pass over the paths (packed, each its own causal block): the context patches, then the path's first <paramref name="fed"/> patches as
    /// observed values. Returns per path its scaler loc and scale and the mapped mixture parameters of the next patch's steps.
    /// </summary>
    private ((float Loc, float Scale)[] Scales, double[][][] Parameters) Pass(PaddedContext context, float[][] paths, int fed)
    {
        int ps = _patchSize;
        int perPath = context.Rows + fed;
        int rows = paths.Length * perPath;
        var patches = new float[rows * ps];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var read = new int[paths.Length];
        var scales = new (float Loc, float Scale)[paths.Length];
        int lastTime = context.Rows == 0 ? 0 : context.Times[^1];
        var values = new float[context.Values.Length + (fed * ps)];
        var observed = new bool[values.Length];
        context.Values.CopyTo(values, 0);
        context.Observed.CopyTo(observed, 0);
        observed.AsSpan(context.Values.Length).Fill(true);
        for (int s = 0; s < paths.Length; s++)
        {
            paths[s].AsSpan(0, fed * ps).CopyTo(values.AsSpan(context.Values.Length));
            var (loc, scale) = MoiraiPatches.Scale(values, observed);
            scales[s] = (loc, scale);
            int block = s * perPath;
            for (int r = 0; r < perPath; r++)
            {
                int row = block + r;
                for (int c = 0; c < ps; c++)
                {
                    patches[(row * ps) + c] = MoiraiPatches.Scaled(values[(r * ps) + c], loc, scale);
                }

                positions[row] = r < context.Rows ? context.Times[r] : lastTime + 1 + (r - context.Rows);
                // Causal in time (uni2ts' packed_causal_attention_mask): a row sees the rows of its path whose time id is at most its own.
                int end = r + 1;
                while (end < context.Rows && context.Times[end] <= positions[row])
                {
                    end++;
                }

                spans[2 * row] = block;
                spans[(2 * row) + 1] = end;   // (first row, row count)
            }

            read[s] = block + perPath - 1;
        }

        var compiled = _compiled;
        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PatchesInput), patches);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.PositionsInput), positions);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.SpansInput), spans);
        compiled.SetInput<int>(Input(compiled, TimeSeriesGraphs.ReadRowsInput), read);
        var run = new RunParameters();
        run.Symbols[TimeSeriesGraphs.PatchSymbol] = rows;
        run.Symbols[TimeSeriesGraphs.ReadSymbol] = paths.Length;
        compiled.Run(run);
        int columns = _mixture.Columns;
        var output = new float[paths.Length * ps * columns];
        compiled.GetOutput<float>(TimeSeriesGraphs.DistributionOutput, output);
        var parameters = new double[paths.Length][][];
        for (int s = 0; s < paths.Length; s++)
        {
            parameters[s] = new double[ps][];
            for (int c = 0; c < ps; c++)
            {
                parameters[s][c] = _mixture.Map(output.AsSpan(((s * ps) + c) * columns, columns));
            }
        }

        return (scales, parameters);
    }

    // The multivariate counterpart of Forecast: per path and target the drawn patches, all targets of a path drawn from one pass and fed back together.
    private TimeSeriesForecastResult Forecast(MoiraiVariates m, int horizon, int sampleCount, VariateSampler sampler, IReadOnlyList<float> levels,
        CancellationToken cancellationToken)
    {
        int ps = _patchSize;
        int patches = m.FuturePatches;
        var paths = new float[sampleCount][][];
        for (int s = 0; s < sampleCount; s++)
        {
            paths[s] = new float[m.Targets][];
            for (int d = 0; d < m.Targets; d++)
            {
                paths[s][d] = new float[patches * ps];
            }
        }

        for (int j = 0; j < patches; j++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (j == 0)
            {
                // Every path starts from the same context: one pass, sampled per path.
                var (scales, parameters) = Pass(m, [paths[0]], 0, cancellationToken);
                for (int s = 0; s < sampleCount; s++)
                {
                    for (int d = 0; d < m.Targets; d++)
                    {
                        Draw(paths[s][d], 0, scales[0][d], parameters[0][d], sampler);
                    }
                }

                continue;
            }

            int length = SequenceRows(m, j);
            int perPass = (int)Math.Clamp(_rowBudget / Math.Max(1, length), 1, MaxPathsPerPass);
            for (int first = 0; first < sampleCount; first += perPass)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var group = paths[first..Math.Min(sampleCount, first + perPass)];
                var (scales, parameters) = Pass(m, group, j, cancellationToken);
                for (int s = 0; s < group.Length; s++)
                {
                    for (int d = 0; d < m.Targets; d++)
                    {
                        Draw(group[s][d], j, scales[s][d], parameters[s][d], sampler);
                    }
                }
            }
        }

        var forecasts = new TimeSeriesForecast[m.Targets];
        for (int d = 0; d < m.Targets; d++)
        {
            forecasts[d] = Summarize([.. paths.Select(path => path[d])], horizon, levels);
        }

        return new TimeSeriesForecastResult(forecasts);
    }

    // The rows of one path's sequence after `fed` fed patches: every variate's context patches, the targets' and known-future covariates' fed patches.
    private static int SequenceRows(MoiraiVariates m, int fed) => (m.ContextPatches * m.Count) + (fed * (m.Targets + m.Known));

    /// <summary>
    /// One multivariate pass over the paths (packed, each its own block), rows by time id: per context patch the rows of all variates, per fed patch the
    /// rows of the targets (the path's drawn values, observed) and the known-future covariates (their horizon values); a row sees the rows of its path
    /// whose time id is at most its own (uni2ts' <c>packed_causal_attention_mask</c>). Returns per path and target the scaler loc and scale (the targets'
    /// over the context and the fed values) and the mapped mixture parameters of the target's next patch (read from its last row).
    /// </summary>
    private ((float Loc, float Scale)[][] Scales, double[][][][] Parameters) Pass(MoiraiVariates m, float[][][] paths, int fed, CancellationToken cancellationToken)
    {
        int ps = _patchSize;
        int variates = m.Count;
        int fedVariates = m.Targets + m.Known;
        int context = m.ContextPatches;
        int length = SequenceRows(m, fed);
        int rows = paths.Length * length;
        int reads = paths.Length * m.Targets;
        var compiled = MultivariateCompiled(m.Columns, rows, reads, cancellationToken);
        var patches = new float[rows * ps];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var oneHot = new float[rows * m.Columns];
        var read = new int[reads];
        var scales = new (float Loc, float Scale)[paths.Length][];
        var rowVariate = new int[length];
        var rowPatch = new int[length];
        var rowTime = new int[length];
        int r = 0;
        for (int p = 0; p < context; p++)
        {
            for (int v = 0; v < variates; v++, r++)
            {
                (rowVariate[r], rowPatch[r], rowTime[r]) = (v, p, m.Times[p]);
            }
        }

        for (int j = 0; j < fed; j++)
        {
            for (int v = 0; v < fedVariates; v++, r++)
            {
                (rowVariate[r], rowPatch[r], rowTime[r]) = (v, context + j, m.FirstFutureTime + j);
            }
        }

        var blockEnd = new int[length];
        for (int i = length - 1; i >= 0; i--)
        {
            blockEnd[i] = i + 1 < length && rowTime[i + 1] == rowTime[i] ? blockEnd[i + 1] : i + 1;
        }

        var targetValues = new float[m.Targets][];
        var targetObserved = new bool[m.Targets][];
        for (int d = 0; d < m.Targets; d++)
        {
            targetValues[d] = new float[(context + fed) * ps];
            targetObserved[d] = new bool[targetValues[d].Length];
            m.Values[d].CopyTo(targetValues[d], 0);
            m.Observed[d].CopyTo(targetObserved[d], 0);
            targetObserved[d].AsSpan(context * ps).Fill(true);
        }

        for (int s = 0; s < paths.Length; s++)
        {
            // The targets' scalers take the path's fed values (no longer prediction rows); the covariates' are the request's.
            scales[s] = ((float, float)[])m.Scales.Clone();
            for (int d = 0; d < m.Targets; d++)
            {
                paths[s][d].AsSpan(0, fed * ps).CopyTo(targetValues[d].AsSpan(context * ps));
                scales[s][d] = MoiraiPatches.Scale(targetValues[d], targetObserved[d]);
            }

            int start = s * length;
            for (int i = 0; i < length; i++)
            {
                int row = start + i;
                int v = rowVariate[i];
                int patch = rowPatch[i];
                var (loc, scale) = scales[s][v];
                for (int c = 0; c < ps; c++)
                {
                    int t = (patch * ps) + c;
                    float value = v < m.Targets ? targetValues[v][t] : patch < context ? m.Values[v][t] : m.Future[v - m.Targets][t - (context * ps)];
                    patches[(row * ps) + c] = MoiraiPatches.Scaled(value, loc, scale);
                }

                positions[row] = rowTime[i];
                spans[2 * row] = start;
                spans[(2 * row) + 1] = blockEnd[i];   // (first row, row count)
                m.OneHot(oneHot, row, v);
                if (v < m.Targets && patch == context + fed - 1)
                {
                    read[(s * m.Targets) + v] = row;
                }
            }
        }

        compiled.SetInput<float>(Input(compiled, TimeSeriesGraphs.PatchesInput), patches);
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
        var parameters = new double[paths.Length][][][];
        for (int s = 0; s < paths.Length; s++)
        {
            parameters[s] = new double[m.Targets][][];
            for (int d = 0; d < m.Targets; d++)
            {
                parameters[s][d] = new double[ps][];
                int offset = ((s * m.Targets) + d) * ps;
                for (int c = 0; c < ps; c++)
                {
                    parameters[s][d][c] = _mixture.Map(output.AsSpan((offset + c) * columns, columns));
                }
            }
        }

        return (scales, parameters);
    }

    // The multivariate graph of a variate column count, compiled for the univariate graph's row bound (the paths per pass keep to it) or more when one path
    // needs more (recompiled, with the bound doubled).
    private CompiledModel MultivariateCompiled(int columns, int rows, int reads, CancellationToken cancellationToken)
    {
        long bound = Math.Max(rows, reads);
        if (_multivariate.TryGetValue(columns, out var entry))
        {
            if (entry.Rows >= bound)
            {
                return entry.Compiled;
            }

            entry.Compiled.Dispose();
            bound = Math.Max(bound, 2 * entry.Rows);
        }

        bound = Math.Max(bound, Math.Max(_rowBudget, 256));
        var bounds = new Dictionary<string, long> { [TimeSeriesGraphs.PatchSymbol] = bound, [TimeSeriesGraphs.ReadSymbol] = bound };
        var compiled = _model.CompileComponent(ModelComponentRoles.Decoder, TimeSeriesGraphs.MixtureDecoderGraph, bounds,
            new Dictionary<string, long> { [TimeSeriesGraphs.VariateColumnsDimension] = columns }, cancellationToken);
        _multivariate[columns] = (compiled, bound);
        return compiled;
    }

    private static Graph.Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);
}
