using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TimeSeries;

/// <summary>
/// The built-in <see cref="ITimeSeriesForecaster"/> over the quantile-decoder form of <see cref="TimeSeriesGraphs"/> (Moirai 2.0), following uni2ts'
/// <c>Moirai2Forecast</c>: the last row of the context predicts <see cref="PredictionLength"/> steps at every level. Longer horizons extend one sequence
/// per level with that level's forecast (each re-scaled with its own statistics, which include the fed-back values), run them packed in one pass, and take
/// the levels of all levels × levels forecasts of every step as the next block. Multivariate requests (several targets, covariates) pack every series as a
/// variate (<see cref="MoiraiVariates"/>, the graph built for <see cref="TimeSeriesGraphs.VariateColumnsDimension"/>), the rows ordered by time id so that
/// uni2ts' attention causal in time across variates is a span per row; the last row of every target predicts it, a sequence per level feeds every target its
/// level's forecast, and a known-future covariate's horizon rows join a pass once the fed rows reach their time.
/// </summary>
internal sealed class QuantileDecoderForecasterClient : ITimeSeriesForecaster
{
    private readonly TaskModel _model;
    private readonly CompiledModel _compiled;
    private readonly Graph.Value _patchesInput;
    private readonly Graph.Value _positionsInput;
    private readonly Graph.Value _spansInput;
    private readonly Graph.Value _readInput;
    private readonly int _patchSize;
    private readonly int _tokens;
    private readonly int _maxHorizon;
    private readonly float[] _levels;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Dictionary<int, (CompiledModel Compiled, long Rows)> _multivariate = [];
    private bool _disposed;

    public QuantileDecoderForecasterClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Component(ModelComponentRoles.Decoder);
        ContextLength = component.ConfigValue(TimeSeriesGraphs.ContextLengthKey, 0);
        _patchSize = component.ConfigValue(TimeSeriesGraphs.PatchSizeKey, 0);
        _tokens = component.ConfigValue(TimeSeriesGraphs.PredictTokensKey, 1);
        PredictionLength = component.ConfigValue(TimeSeriesGraphs.PredictionLengthKey, _tokens * _patchSize);
        _maxHorizon = component.ConfigValue(TimeSeriesGraphs.MaxHorizonKey, 2048);
        _levels = TimeSeriesQuantiles.Parse(component.ConfigValue(TimeSeriesGraphs.QuantilesKey, ""));
        _compiled = model.CompileComponent(ModelComponentRoles.Decoder, TimeSeriesGraphs.QuantileDecoderGraph);
        _patchesInput = Input(TimeSeriesGraphs.PatchesInput);
        _positionsInput = Input(TimeSeriesGraphs.PositionsInput);
        _spansInput = Input(TimeSeriesGraphs.SpansInput);
        _readInput = Input(TimeSeriesGraphs.ReadRowsInput);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int ContextLength { get; }

    public int PredictionLength { get; }

    public IReadOnlyList<float> QuantileLevels => _levels;

    /// <summary>Moirai forecasts several targets jointly and uses covariates (past-only and known-future).</summary>
    public bool SupportsCovariates => true;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<TimeSeriesForecast> ForecastAsync(ReadOnlyMemory<float> history, TimeSeriesForecastOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TimeSeriesHistory.Validate(history.Span);
        int horizon = options?.Horizon ?? PredictionLength;
        ArgumentOutOfRangeException.ThrowIfLessThan(horizon, 1, nameof(options));
        if (horizon > _maxHorizon)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The horizon {horizon} exceeds the model's longest horizon {_maxHorizon}.");
        }

        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, _levels);
        var context = history.ToArray();
        return BackgroundCompute.RunAsync(_gate, () => Forecast(context, horizon, levels, cancellationToken), cancellationToken);
    }

    public async Task<TimeSeriesMultivariateForecast> ForecastAsync(TimeSeriesForecastRequest request, TimeSeriesForecastOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(request);
        int horizon = TimeSeriesHistory.Horizon(request, options, PredictionLength);
        TimeSeriesHistory.Validate(request, horizon);
        if (horizon > _maxHorizon)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The horizon {horizon} exceeds the model's longest horizon {_maxHorizon}.");
        }

        if (request.Targets.Count == 1 && request.Covariates.Count == 0)
        {
            return new TimeSeriesMultivariateForecast([await ForecastAsync(request.Targets[0], (options ?? new()) with { Horizon = horizon }, cancellationToken).ConfigureAwait(false)]);
        }

        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, _levels);
        var variates = MoiraiVariates.Create(request, ContextLength, horizon, _patchSize);
        return await BackgroundCompute.RunAsync(_gate, () => Forecast(variates, horizon, levels, cancellationToken), cancellationToken).ConfigureAwait(false);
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

    private Graph.Value Input(string name) => _compiled.Graph.Inputs.First(v => v.Input!.Name == name);

    private TimeSeriesForecast Forecast(float[] history, int horizon, IReadOnlyList<float> levels, CancellationToken cancellationToken)
    {
        int ps = _patchSize;
        int count = _levels.Length;
        var window = history.Length <= ContextLength ? history : history[^ContextLength..];
        var (values, observed) = MoiraiPatches.Pad(window, ps);
        var times = MoiraiPatches.TimeIds(observed, ps);
        int patches = (horizon + ps - 1) / ps;
        var native = new float[count][];
        for (int q = 0; q < count; q++)
        {
            native[q] = new float[patches * ps];
        }

        // The first pass: the context alone; its last row predicts the first tokens at every level.
        var first = Run(values, observed, times, [native[0]], 0, cancellationToken)[0];
        int filled = Math.Min(_tokens, patches);
        for (int j = 0; j < filled; j++)
        {
            for (int q = 0; q < count; q++)
            {
                first.AsSpan(((j * count) + q) * ps, ps).CopyTo(native[q].AsSpan(j * ps));
            }
        }

        var pool = new float[count * count];
        while (filled < patches)
        {
            int take = Math.Min(_tokens, patches - filled);
            var outputs = Run(values, observed, times, native, filled, cancellationToken);
            for (int j = 0; j < take; j++)
            {
                for (int column = 0; column < ps; column++)
                {
                    for (int s = 0; s < count; s++)
                    {
                        for (int q = 0; q < count; q++)
                        {
                            pool[(s * count) + q] = outputs[s][(((j * count) + q) * ps) + column];
                        }
                    }

                    Array.Sort(pool);
                    for (int q = 0; q < count; q++)
                    {
                        native[q][((filled + j) * ps) + column] = TimeSeriesQuantiles.Of(pool, _levels[q]);
                    }
                }
            }

            filled += take;
        }

        var forecasts = native.Select(row => row[..horizon]).ToArray();
        int median = TimeSeriesQuantiles.IndexOf(_levels, 0.5f);
        var mean = median >= 0 ? (float[])forecasts[median].Clone() : TimeSeriesQuantiles.Select(_levels, forecasts, [0.5f])[0];
        return new TimeSeriesForecast(levels, TimeSeriesQuantiles.Select(_levels, forecasts, levels), mean);
    }

    // One pass over the sequences "context + the first `filled` forecast patches of sequence s" (one sequence per entry of `sequences`), packed:
    // per sequence the de-scaled prediction of its last row, [tokens][levels][patch size].
    private float[][] Run(float[] values, bool[] observed, int[] times, float[][] sequences, int filled, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int ps = _patchSize;
        int context = times.Length;
        int length = context + filled;
        int rows = sequences.Length * length;
        int width = 2 * ps;
        var patches = new float[rows * width];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var read = new int[sequences.Length];
        var scales = new (float Loc, float Scale)[sequences.Length];
        var sequenceValues = new float[length * ps];
        var sequenceObserved = new bool[length * ps];
        values.CopyTo(sequenceValues, 0);
        observed.CopyTo(sequenceObserved, 0);
        sequenceObserved.AsSpan(values.Length).Fill(true);
        var sequenceTimes = new int[length];
        times.CopyTo(sequenceTimes, 0);
        for (int j = 0; j < filled; j++)
        {
            sequenceTimes[context + j] = times[^1] + 1 + j;
        }

        for (int s = 0; s < sequences.Length; s++)
        {
            sequences[s].AsSpan(0, filled * ps).CopyTo(sequenceValues.AsSpan(values.Length));
            var (loc, scale) = MoiraiPatches.Scale(sequenceValues, sequenceObserved);
            scales[s] = (loc, scale);
            int start = s * length;
            read[s] = start + length - 1;
            for (int r = 0; r < length; r++)
            {
                int row = start + r;
                for (int c = 0; c < ps; c++)
                {
                    int i = (r * ps) + c;
                    patches[(row * width) + c] = MoiraiPatches.Scaled(sequenceValues[i], loc, scale);
                    patches[(row * width) + ps + c] = sequenceObserved[i] ? 1f : 0f;
                }

                // Causal in time: the rows whose time id is at most this row's (leading unobserved patches share id 0 and see each other).
                int end = r;
                while (end + 1 < length && sequenceTimes[end + 1] == sequenceTimes[r])
                {
                    end++;
                }

                positions[row] = sequenceTimes[r];
                spans[2 * row] = start;
                spans[(2 * row) + 1] = end + 1;
            }
        }

        _compiled.SetInput<float>(_patchesInput, patches);
        _compiled.SetInput<int>(_positionsInput, positions);
        _compiled.SetInput<int>(_spansInput, spans);
        _compiled.SetInput<int>(_readInput, read);
        var run = new RunParameters();
        run.Symbols[TimeSeriesGraphs.PatchSymbol] = rows;
        run.Symbols[TimeSeriesGraphs.ReadSymbol] = sequences.Length;
        _compiled.Run(run);
        int size = _tokens * _levels.Length * ps;
        var output = new float[sequences.Length * size];
        _compiled.GetOutput<float>(TimeSeriesGraphs.TokenQuantilesOutput, output);
        var result = new float[sequences.Length][];
        for (int s = 0; s < sequences.Length; s++)
        {
            result[s] = new float[size];
            for (int i = 0; i < size; i++)
            {
                result[s][i] = (output[(s * size) + i] * scales[s].Scale) + scales[s].Loc;
            }
        }

        return result;
    }

    // The multivariate counterpart of Forecast: per target the native forecasts of every level, fed back per level for longer horizons.
    private TimeSeriesMultivariateForecast Forecast(MoiraiVariates m, int horizon, IReadOnlyList<float> levels, CancellationToken cancellationToken)
    {
        int ps = _patchSize;
        int count = _levels.Length;
        int patches = m.FuturePatches;
        var native = new float[m.Targets][][];
        for (int d = 0; d < m.Targets; d++)
        {
            native[d] = new float[count][];
            for (int q = 0; q < count; q++)
            {
                native[d][q] = new float[patches * ps];
            }
        }

        // The first pass: the context alone; every target's last row predicts its first tokens at every level.
        var first = Run(m, native, 1, 0, cancellationToken)[0];
        int filled = Math.Min(_tokens, patches);
        for (int d = 0; d < m.Targets; d++)
        {
            for (int j = 0; j < filled; j++)
            {
                for (int q = 0; q < count; q++)
                {
                    first[d].AsSpan(((j * count) + q) * ps, ps).CopyTo(native[d][q].AsSpan(j * ps));
                }
            }
        }

        var pool = new float[count * count];
        while (filled < patches)
        {
            int take = Math.Min(_tokens, patches - filled);
            var outputs = Run(m, native, count, filled, cancellationToken);
            for (int d = 0; d < m.Targets; d++)
            {
                for (int j = 0; j < take; j++)
                {
                    for (int column = 0; column < ps; column++)
                    {
                        for (int s = 0; s < count; s++)
                        {
                            for (int q = 0; q < count; q++)
                            {
                                pool[(s * count) + q] = outputs[s][d][(((j * count) + q) * ps) + column];
                            }
                        }

                        Array.Sort(pool);
                        for (int q = 0; q < count; q++)
                        {
                            native[d][q][((filled + j) * ps) + column] = TimeSeriesQuantiles.Of(pool, _levels[q]);
                        }
                    }
                }
            }

            filled += take;
        }

        int median = TimeSeriesQuantiles.IndexOf(_levels, 0.5f);
        var forecasts = new TimeSeriesForecast[m.Targets];
        for (int d = 0; d < m.Targets; d++)
        {
            var rows = native[d].Select(row => row[..horizon]).ToArray();
            var mean = median >= 0 ? (float[])rows[median].Clone() : TimeSeriesQuantiles.Select(_levels, rows, [0.5f])[0];
            forecasts[d] = new TimeSeriesForecast(levels, TimeSeriesQuantiles.Select(_levels, rows, levels), mean);
        }

        return new TimeSeriesMultivariateForecast(forecasts);
    }

    // One pass over `sequences` packed sequences of the request; sequence s feeds every target the first `filled` patches of its level s forecast
    // (native[target][s]). Rows by time id: per context patch the rows of all variates, per fed patch the rows of the targets and known-future covariates.
    // Returns per sequence and target the de-scaled prediction of the target's last row, [tokens][levels][patch size].
    private float[][][] Run(MoiraiVariates m, float[][][] native, int sequences, int filled, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int ps = _patchSize;
        int width = 2 * ps;
        int variates = m.Count;
        int fedVariates = m.Targets + m.Known;
        int context = m.ContextPatches;
        int length = (context * variates) + (filled * fedVariates);
        int rows = sequences * length;
        int reads = sequences * m.Targets;
        var compiled = MultivariateCompiled(m.Columns, rows, reads, cancellationToken);
        var patches = new float[rows * width];
        var positions = new int[rows];
        var spans = new int[rows * 2];
        var oneHot = new float[rows * m.Columns];
        var read = new int[reads];
        var scales = new (float Loc, float Scale)[sequences][];
        // The layout of one sequence: per row its variate, patch (context patches first, then the fed ones) and time id; the row count up to the end of its
        // time id's block.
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

        for (int j = 0; j < filled; j++)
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
            targetValues[d] = new float[(context + filled) * ps];
            targetObserved[d] = new bool[targetValues[d].Length];
            m.Values[d].CopyTo(targetValues[d], 0);
            m.Observed[d].CopyTo(targetObserved[d], 0);
            targetObserved[d].AsSpan(context * ps).Fill(true);
        }

        for (int s = 0; s < sequences; s++)
        {
            // The targets' scalers take the fed-back values (uni2ts: no longer prediction rows); the covariates' are the request's.
            scales[s] = ((float, float)[])m.Scales.Clone();
            for (int d = 0; d < m.Targets; d++)
            {
                native[d][s].AsSpan(0, filled * ps).CopyTo(targetValues[d].AsSpan(context * ps));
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
                    (float value, bool observed) = v < m.Targets ? (targetValues[v][t], targetObserved[v][t])
                        : patch < context ? (m.Values[v][t], m.Observed[v][t])
                        : (m.Future[v - m.Targets][t - (context * ps)], m.FutureObserved[v - m.Targets][t - (context * ps)]);
                    patches[(row * width) + c] = MoiraiPatches.Scaled(value, loc, scale);
                    patches[(row * width) + ps + c] = observed ? 1f : 0f;
                }

                positions[row] = rowTime[i];
                spans[2 * row] = start;
                spans[(2 * row) + 1] = blockEnd[i];
                m.OneHot(oneHot, row, v);
                if (v < m.Targets && patch == context + filled - 1)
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
        int size = _tokens * _levels.Length * ps;
        var output = new float[reads * size];
        compiled.GetOutput<float>(TimeSeriesGraphs.TokenQuantilesOutput, output);
        var result = new float[sequences][][];
        for (int s = 0; s < sequences; s++)
        {
            result[s] = new float[m.Targets][];
            for (int d = 0; d < m.Targets; d++)
            {
                var (loc, scale) = scales[s][d];
                result[s][d] = new float[size];
                int offset = ((s * m.Targets) + d) * size;
                for (int i = 0; i < size; i++)
                {
                    result[s][d][i] = (output[offset + i] * scale) + loc;
                }
            }
        }

        return result;
    }

    // The multivariate graph of a variate column count, compiled for at least `rows` patch rows (recompiled, with the bound doubled, when a request needs
    // more).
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

        bound = Math.Max(bound, 256);
        var bounds = new Dictionary<string, long> { [TimeSeriesGraphs.PatchSymbol] = bound, [TimeSeriesGraphs.ReadSymbol] = bound };
        var compiled = _model.CompileComponent(ModelComponentRoles.Decoder, TimeSeriesGraphs.QuantileDecoderGraph, bounds,
            new Dictionary<string, long> { [TimeSeriesGraphs.VariateColumnsDimension] = columns }, cancellationToken);
        _multivariate[columns] = (compiled, bound);
        return compiled;
    }

    private static Graph.Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);
}
