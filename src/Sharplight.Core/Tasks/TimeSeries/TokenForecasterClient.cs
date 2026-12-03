using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.TimeSeries;

/// <summary>
/// The built-in <see cref="ITimeSeriesForecaster"/> over the token form of <see cref="TimeSeriesGraphs"/> (Chronos), following the chronos-forecasting pipeline:
/// the context is mean-scaled and quantized into bin tokens (plus the end token), encoded once, and every sample path is drawn token by token from the decoder
/// (temperature, top-k; the end token is suppressed); the tokens map back to the bin centers. Horizons beyond <see cref="PredictionLength"/> continue from the
/// context extended by the median path. Leading missing values are dropped (the reference masks them); missing values inside the context become padding tokens
/// that, as in the reference's <c>attention_mask</c>, the encoder's self-attention masks through its key-bias input (<see cref="Architectures.EncoderDecoderAdapter.KeyBiasInput"/>)
/// and the decoder's cross-attention does not see (it gets the encoder output of the observed rows only). Graphs stored before #93 lack the key-bias input: their
/// padding tokens stay visible to the encoder.
/// </summary>
/// <remarks>
/// <para>Batched sample paths (#116): the decoder runs the stored <c>decode</c> graph rewritten by <see cref="TokenPathBatching"/>, so one pass draws the next
/// token of many paths (lanes): up to <see cref="LanesPerPass"/> paths, of up to <see cref="ContextsPerPass"/> series of a
/// <see cref="ForecastBatchAsync"/> call (each lane's cross-attention sees its own series' encoder rows). Both are sized from the model's state memory.</para>
/// <para>Seeded sampling: each series draws from <c>new Random(seed)</c> as a single <see cref="ForecastAsync(ReadOnlyMemory{float}, TimeSeriesForecastOptions?, CancellationToken)"/>
/// would; per 64-step block it hands every path its own generator, <c>new Random(series.Next())</c> in path order, and the path draws its tokens from that
/// alone. A seed therefore gives the same paths however the lanes are grouped into passes (other series in the batch, lane capacity) — up to float
/// differences in the batched logits — but not the draws of the one-path-at-a-time decoder before #116.</para>
/// </remarks>
internal sealed class TokenForecasterClient : ITimeSeriesForecaster
{
    private const string OutputRowsSymbol = "R";
    // Lane and context caps of the batched decoder (#122): on the RTX 4090 a full 8-series batch of default forecasts (160 paths) in one pass per step
    // is 1.4x faster than in three 64-lane passes, and 256 lanes are no slower for a single forecast (CPU as well).
    private const int MaxLanes = 256;
    private const int MaxContexts = 8;
    // Bytes of per-lane KV rows, and of shared cross-attention rows, the batched decoder may add: more on a discrete GPU (its own memory), where chronos-t5-base /
    // -large then get 256 / 168 lanes and 8 contexts (8-series batch 1.4x / 1.8x faster than at 256 MiB); CPU and integrated devices share host memory.
    private const long StateBudget = 256L << 20;
    private const long DiscreteStateBudget = 1024L << 20;
    private static readonly float[] s_levels = [0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f];
    private readonly TaskModel _model;
    private readonly CompiledModel _encoder;
    private readonly CompiledModel _decoder;
    private readonly Value _encoderTokens;
    private readonly Value? _keyBias;
    private readonly Value _decoderTokens;
    private readonly Value _encoderOutput;
    private readonly Value? _sourceSpans;
    private readonly Value? _outputRows;
    private readonly Value _laneRows;
    private readonly Value _laneRuns;
    private readonly int _vocabularyOut;   // logits per row
    private readonly int _width;
    private readonly int _specialTokens;
    private readonly int _padToken;
    private readonly int _endToken;
    private readonly int _vocabulary;
    private readonly int _startToken;
    private readonly float[] _centers;
    private readonly float[] _boundaries;
    private readonly int _defaultSamples;
    private readonly float _defaultTemperature;
    private readonly int _defaultTopK;
    private readonly RunParameters _run = new();
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public TokenForecasterClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Component(ModelComponentRoles.Encoder);
        ContextLength = component.ConfigValue(TimeSeriesGraphs.ContextLengthKey, 512);
        PredictionLength = component.ConfigValue(TimeSeriesGraphs.PredictionLengthKey, 64);
        _vocabulary = component.ConfigValue(TimeSeriesGraphs.BinCountKey, 4096);
        _specialTokens = component.ConfigValue(TimeSeriesGraphs.SpecialTokensKey, 2);
        _padToken = component.ConfigValue(TimeSeriesGraphs.PadTokenKey, 0);
        _endToken = component.ConfigValue(TimeSeriesGraphs.EndTokenKey, 1);
        _defaultSamples = component.ConfigValue(TimeSeriesGraphs.SampleCountKey, 20);
        _defaultTemperature = component.ConfigValue(TimeSeriesGraphs.TemperatureKey, 1f);
        _defaultTopK = component.ConfigValue(TimeSeriesGraphs.TopKKey, 50);
        (_centers, _boundaries) = Bins(component.ConfigValue(TimeSeriesGraphs.LowLimitKey, -15f), component.ConfigValue(TimeSeriesGraphs.HighLimitKey, 15f),
            _vocabulary - _specialTokens - 1);
        _startToken = Convert.ToInt32(model.Definition.Properties.GetValueOrDefault(WellKnown.DecoderStartToken, 0), System.Globalization.CultureInfo.InvariantCulture);
        _encoder = model.CompileComponent(ModelComponentRoles.Encoder);
        try
        {
            _decoder = CompileDecoder(model, out int lanes, out int contexts);
            LanesPerPass = lanes;
            ContextsPerPass = contexts;
        }
        catch
        {
            _encoder.Dispose();
            throw;
        }

        _encoderTokens = _encoder.Graph.Input(InputRole.TokenIds);
        _keyBias = _encoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == Architectures.EncoderDecoderAdapter.KeyBiasInput);
        _decoderTokens = _decoder.Graph.Input(InputRole.TokenIds);
        _encoderOutput = _decoder.Graph.Input(InputRole.EncoderOutput);
        _sourceSpans = _decoder.Graph.TryInput(InputRole.RowSpans);
        _outputRows = _decoder.Graph.TryInput(InputRole.OutputRows);
        _laneRows = _decoder.Graph.Input(InputRole.SequenceRows);
        _laneRuns = _decoder.Graph.Input(InputRole.SequenceRuns);
        _width = (int)_encoder.Graph.Outputs[WellKnown.EncoderOutput].Shape[-1].Fixed;
        _vocabularyOut = (int)_decoder.Graph.Outputs[WellKnown.LogitsOutput].Shape[-1].Fixed;
        if (_decoder.Graph.Outputs.ContainsKey(WellKnown.HiddenOutput))
        {
            _run.SkipOutputs.Add(WellKnown.HiddenOutput);
        }

        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int ContextLength { get; }

    public int PredictionLength { get; }

    public IReadOnlyList<float> QuantileLevels => s_levels;

    /// <summary>Sample paths one decoder pass advances (the batched decoder's KV cache slots).</summary>
    internal int LanesPerPass { get; }

    /// <summary>Series (encoded contexts) whose paths share one decoder pass.</summary>
    internal int ContextsPerPass { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    // The arguments are checked before the returned task starts, as the one-path client did.
    public Task<TimeSeriesForecast> ForecastAsync(ReadOnlyMemory<float> history, TimeSeriesForecastOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TimeSeriesHistory.Validate(history.Span);
        return First(ForecastBatchAsync([history], options, cancellationToken));

        static async Task<TimeSeriesForecast> First(Task<IReadOnlyList<TimeSeriesForecast>> forecasts) => (await forecasts.ConfigureAwait(false))[0];
    }

    public Task<IReadOnlyList<TimeSeriesForecast>> ForecastBatchAsync(IReadOnlyList<ReadOnlyMemory<float>> histories, TimeSeriesForecastOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var levels = TimeSeriesQuantiles.Requested(options?.QuantileLevels, s_levels);
        return Summarized(SamplePathsAsync(histories, options, LanesPerPass, cancellationToken), levels);

        static async Task<IReadOnlyList<TimeSeriesForecast>> Summarized(Task<float[][][]> paths, IReadOnlyList<float> levels)
            => [.. (await paths.ConfigureAwait(false)).Select(p => Summarize(p, levels))];
    }

    /// <summary>
    /// The sample paths behind <see cref="ForecastBatchAsync"/>: [series][path][step], with at most <paramref name="lanesPerPass"/> paths per decoder pass
    /// (1: one path at a time, as before #116).
    /// </summary>
    internal Task<float[][][]> SamplePathsAsync(IReadOnlyList<ReadOnlyMemory<float>> histories, TimeSeriesForecastOptions? options, int lanesPerPass,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TimeSeriesHistory.Validate(histories);
        ArgumentOutOfRangeException.ThrowIfLessThan(lanesPerPass, 1);
        int horizon = options?.Horizon ?? PredictionLength;
        ArgumentOutOfRangeException.ThrowIfLessThan(horizon, 1, nameof(options));
        int samples = options?.SampleCount ?? _defaultSamples;
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 1, nameof(options));
        float temperature = options?.Temperature ?? _defaultTemperature;
        if (!(temperature > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(options), "The temperature must be positive.");
        }

        int topK = options?.TopK ?? _defaultTopK;
        int? seed = options?.Seed;
        int lanes = Math.Min(lanesPerPass, LanesPerPass);
        var contexts = histories.Select(history => history.ToArray()).ToArray();
        return BackgroundCompute.RunAsync(_gate, () => SamplePaths(contexts, horizon, samples, temperature, topK, seed, lanes, cancellationToken), cancellationToken);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _decoder.Dispose();
        _encoder.Dispose();
        _gate.Dispose();
    }

    // The decode graph with a lane axis (TokenPathBatching), with as many lanes and shared contexts as the state budget allows (at least the default
    // sample count of lanes, so a default forecast takes one pass per step).
    private CompiledModel CompileDecoder(TaskModel model, out int lanes, out int contexts)
    {
        var component = model.Description.Component(ModelComponentRoles.Decoder);
        var graph = model.ComponentGraph(ModelComponentRoles.Decoder);
        long laneContext = component.SymbolBounds.GetValueOrDefault(WellKnown.ContextSymbol, PredictionLength + 1);
        long budget = model.Options.Devices.FirstOrDefault()?.Device.Info.Kind == DeviceKind.DiscreteGpu ? DiscreteStateBudget : StateBudget;
        double laneBytes = 0;
        double contextBytes = 0;
        foreach (var state in graph.States.Select(v => v.State!).Distinct())
        {
            double row = (double)state.Type.BlockBytes / state.Type.BlockSize * state.Shape.Dims.Skip(1).Aggregate(1L, (n, d) => n * d.Fixed);
            if (MultiSequence.IsKvState(state))
            {
                laneBytes += row * laneContext;
            }
            else
            {
                contextBytes += row * state.Shape[0].Fixed;
            }
        }

        lanes = (int)Math.Clamp(budget / Math.Max(laneBytes, 1), 1, MaxLanes);
        lanes = Math.Max(lanes, Math.Min(_defaultSamples, MaxLanes));
        // Without per-row source spans every lane would see all the cross-attention rows: one context per pass.
        contexts = graph.TryInput(InputRole.RowSpans) is null ? 1 : (int)Math.Clamp(budget / Math.Max(contextBytes, 1), 1, Math.Min(MaxContexts, lanes));
        var bounds = new Dictionary<string, long>(component.SymbolBounds, StringComparer.Ordinal);
        bounds.Remove(WellKnown.TokenSymbol);
        bounds.Remove(WellKnown.ContextSymbol);
        bounds[WellKnown.EncoderSymbol] = component.SymbolBounds.GetValueOrDefault(WellKnown.EncoderSymbol, ContextLength + 1) * contexts;
        bounds[OutputRowsSymbol] = lanes;
        bounds[WellKnown.RunSymbol] = lanes;
        return model.Compile(TokenPathBatching.Transform(graph, lanes, contexts), bounds, maxTokens: lanes, contextLength: lanes * laneContext);
    }

    // torch.linspace(low, high, n) centers and the midpoints between them as bucket boundaries, with open outer buckets.
    private static (float[] Centers, float[] Boundaries) Bins(float low, float high, int count)
    {
        var centers = new float[count];
        double step = (high - (double)low) / (count - 1);
        for (int i = 0; i < count; i++)
        {
            centers[i] = i < count / 2 ? (float)(low + (i * step)) : (float)(high - ((count - 1 - i) * step));
        }

        var boundaries = new float[count + 1];
        boundaries[0] = -1e20f;
        boundaries[^1] = 1e20f;
        for (int i = 1; i < count; i++)
        {
            boundaries[i] = (centers[i - 1] + centers[i]) / 2;
        }

        return (centers, boundaries);
    }

    private float[][][] SamplePaths(float[][] histories, int horizon, int sampleCount, float temperature, int topK, int? seed, int lanesPerPass,
        CancellationToken cancellationToken)
    {
        int seriesCount = histories.Length;
        var generators = new Random[seriesCount];
        var paths = new float[seriesCount][][];
        var contexts = new float[seriesCount][];
        for (int i = 0; i < seriesCount; i++)
        {
            generators[i] = seed is { } value ? new Random(value) : new Random();
            contexts[i] = histories[i];
            paths[i] = new float[sampleCount][];
            for (int s = 0; s < sampleCount; s++)
            {
                paths[i][s] = new float[horizon];
            }
        }

        var samplers = new Sampling[lanesPerPass];
        for (int l = 0; l < samplers.Length; l++)
        {
            samplers[l] = new Sampling(temperature, topK);
        }

        var lanes = new Lane[seriesCount * sampleCount];
        var sources = new Source[seriesCount];
        var median = new float[sampleCount];
        for (int done = 0; done < horizon;)
        {
            int steps = Math.Min(horizon - done, PredictionLength);
            for (int i = 0; i < seriesCount; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                sources[i] = Encode(contexts[i]);
                for (int s = 0; s < sampleCount; s++)
                {
                    lanes[(i * sampleCount) + s] = new Lane(i, s, new Random(generators[i].Next()), new int[steps]);
                }
            }

            // Passes of up to lanesPerPass lanes from up to ContextsPerPass series, in (series, path) order.
            for (int first = 0; first < lanes.Length;)
            {
                int end = first;
                int distinct = 0;
                while (end < lanes.Length && end - first < lanesPerPass
                       && (end == first || lanes[end].Series == lanes[end - 1].Series || distinct < ContextsPerPass))
                {
                    if (end == first || lanes[end].Series != lanes[end - 1].Series)
                    {
                        distinct++;
                    }

                    end++;
                }

                Decode(lanes.AsSpan(first, end - first), sources, steps, samplers, cancellationToken);
                first = end;
            }

            foreach (var lane in lanes)
            {
                float scale = sources[lane.Series].Scale;
                for (int t = 0; t < steps; t++)
                {
                    int bin = Math.Clamp(lane.Tokens[t] - _specialTokens - 1, 0, _centers.Length - 1);
                    paths[lane.Series][lane.Path][done + t] = _centers[bin] * scale;
                }
            }

            done += steps;
            if (done < horizon)
            {
                // The next block continues from the context extended by the median path (torch.median: the lower middle sample).
                for (int i = 0; i < seriesCount; i++)
                {
                    var extension = new float[steps];
                    for (int t = 0; t < steps; t++)
                    {
                        for (int s = 0; s < sampleCount; s++)
                        {
                            median[s] = paths[i][s][done - steps + t];
                        }

                        Array.Sort(median);
                        extension[t] = median[(sampleCount - 1) / 2];
                    }

                    contexts[i] = [.. contexts[i], .. extension];
                }
            }
        }

        return paths;
    }

    private static TimeSeriesForecast Summarize(float[][] paths, IReadOnlyList<float> levels)
    {
        int sampleCount = paths.Length;
        int horizon = paths[0].Length;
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

    // Tokenizes the last ContextLength values (leading missing values dropped) and runs the encoder: the rows the cross-attention sees, and the scale.
    private Source Encode(float[] history)
    {
        var context = history.Length > ContextLength ? history[^ContextLength..] : history;
        int first = 0;
        while (first < context.Length && float.IsNaN(context[first]))
        {
            first++;
        }

        context = context[first..];
        float scale = (float)TimeSeriesHistory.MeanAbsoluteScale(context);
        var tokens = new int[context.Length + (_endToken >= 0 ? 1 : 0)];
        var bias = new float[tokens.Length];   // 0: observed (and the end token), -1e9: missing
        bool masked = false;
        for (int i = 0; i < context.Length; i++)
        {
            bool missing = float.IsNaN(context[i]);
            tokens[i] = missing ? _padToken : Math.Clamp(Bucket(context[i] / scale) + _specialTokens, 0, _vocabulary - 1);
            bias[i] = missing ? -1e9f : 0f;
            masked |= missing;
        }

        if (_endToken >= 0)
        {
            tokens[^1] = _endToken;
        }

        _encoder.SetInput<int>(_encoderTokens, tokens);
        if (_keyBias is not null)
        {
            _encoder.SetInput<float>(_keyBias, bias);
        }

        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = tokens.Length;
        _encoder.Run(run);
        var encoded = new float[tokens.Length * _width];
        _encoder.GetOutput<float>(WellKnown.EncoderOutput, encoded);
        if (_keyBias is not null && masked)
        {
            // The cross-attention sees the observed rows only: dropping the masked rows is exact (their keys would get no weight).
            int kept = 0;
            for (int i = 0; i < tokens.Length; i++)
            {
                if (bias[i] == 0f)
                {
                    encoded.AsSpan(i * _width, _width).CopyTo(encoded.AsSpan(kept * _width));
                    kept++;
                }
            }

            return new Source(encoded[..(kept * _width)], kept, scale);
        }

        return new Source(encoded, tokens.Length, scale);
    }

    // torch.bucketize(right=True): the index of the first boundary above the value.
    private int Bucket(float value)
    {
        int low = 0;
        int high = _boundaries.Length;
        while (low < high)
        {
            int mid = (low + high) >>> 1;
            if (_boundaries[mid] <= value)
            {
                low = mid + 1;
            }
            else
            {
                high = mid;
            }
        }

        return low;
    }

    // Draws `steps` tokens of every lane from the decoder start token, one pass per step. The first pass writes the encoder rows of the lanes' series
    // into the shared cross-attention states, back to back; lane l owns KV cache slot l.
    private void Decode(ReadOnlySpan<Lane> lanes, Source[] sources, int steps, Sampling[] samplers, CancellationToken cancellationToken)
    {
        int count = lanes.Length;
        var spans = new int[count * 2];
        var offsets = new Dictionary<int, int>();
        int sourceRows = 0;
        for (int l = 0; l < count; l++)
        {
            int series = lanes[l].Series;
            if (!offsets.TryGetValue(series, out int offset))
            {
                offsets[series] = offset = sourceRows;
                sourceRows += sources[series].Rows;
            }

            spans[2 * l] = offset;
            spans[(2 * l) + 1] = sources[series].Rows;
        }

        var source = new float[sourceRows * _width];
        foreach (var (series, offset) in offsets)
        {
            sources[series].Encoded.CopyTo(source.AsSpan(offset * _width));
        }

        var tokens = new int[count];
        var rows = new int[count * 4];
        var runs = new int[count * 4];
        var outputRows = new int[count];
        var logits = new float[count * _vocabularyOut];
        var laneArray = lanes.ToArray();
        for (int l = 0; l < count; l++)
        {
            tokens[l] = _startToken;
            outputRows[l] = l;
        }

        for (int position = 0; position < steps; position++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int l = 0; l < count; l++)
            {
                rows[4 * l] = l;                  // slot, position, run rows, run index
                rows[(4 * l) + 1] = position;
                rows[(4 * l) + 2] = 1;
                rows[(4 * l) + 3] = l;
                runs[4 * l] = l;                  // slot, first row, rows, first position
                runs[(4 * l) + 1] = l;
                runs[(4 * l) + 2] = 1;
                runs[(4 * l) + 3] = position;
            }

            int encoderRows = position == 0 ? sourceRows : 0;
            _decoder.SetInput<int>(_decoderTokens, tokens);
            _decoder.SetInput<float>(_encoderOutput, source.AsSpan(0, encoderRows * _width));
            if (_sourceSpans is not null)
            {
                _decoder.SetInput<int>(_sourceSpans, spans);
            }

            if (_outputRows is not null)
            {
                _decoder.SetInput<int>(_outputRows, outputRows);
            }

            _decoder.SetInput<int>(_laneRows, rows);
            _decoder.SetInput<int>(_laneRuns, runs);
            _run.Symbols[WellKnown.TokenSymbol] = count;
            _run.Symbols[WellKnown.EncoderSymbol] = encoderRows;
            _run.Symbols[OutputRowsSymbol] = count;
            _run.Symbols[WellKnown.RunSymbol] = count;
            _run.Symbols[WellKnown.EmptyRunsStepSymbol] = 0;
            _run.Scalars[WellKnown.PastScalar] = position;
            _run.Scalars[WellKnown.SourcePastScalar] = 0;
            _decoder.Run(_run);
            _decoder.GetOutput<float>(WellKnown.LogitsOutput, logits);
            int step = position;
            // Every lane draws from its own generator, so the lanes sample in parallel and in any order.
            Parallel.For(0, count, l =>
            {
                var row = logits.AsSpan(l * _vocabularyOut, _vocabularyOut);
                if (_endToken >= 0)
                {
                    row[_endToken] = float.NegativeInfinity;   // min_new_tokens = the steps: no early end
                }

                int token = samplers[l].Next(row, laneArray[l].Random);
                tokens[l] = token;
                laneArray[l].Tokens[step] = token;
            });
        }
    }

    // One sample path of one series: its generator and its tokens of the current block.
    private readonly record struct Lane(int Series, int Path, Random Random, int[] Tokens);

    // One encoded context: the encoder rows the cross-attention sees and the context's scale.
    private readonly record struct Source(float[] Encoded, int Rows, float Scale);
}
