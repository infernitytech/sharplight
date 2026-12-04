using System.Diagnostics;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Scoring;

/// <summary>
/// Runs a model's <see cref="WellKnown.ScoreSpansGraph"/> on one prompt per forward pass: the prompt is a single packed sequence, its question
/// and option spans fill the span tables, and the scores of the options come back in option order. A graph with states (a recurrent or hybrid
/// trunk) is run from reset states at offset 0. A model with a <see cref="WellKnown.ScoreSpansMultimodalGraph"/> (Clef with its vision tower)
/// runs that graph instead, so a prompt may carry image rows (<see cref="SpanPromptMedia"/>); text prompts upload zero embedding rows. Not
/// thread-safe; callers serialize.
/// </summary>
internal sealed class SpanScoringRunner : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly Value _tokens, _positions, _questions, _options;
    private readonly Value? _rowSpans, _seqSpans, _embeddings, _mask;
    private readonly int _hidden;
    private float[] _zeroEmbeddings = [], _zeroMask = [];
    private readonly int _positionAxes;
    private readonly bool _stateful;
    private readonly RunParameters _run = new();

    /// <summary>Most tokens per prompt.</summary>
    public int MaxTokens { get; }
    /// <summary>Most questions per prompt.</summary>
    public int MaxQuestions { get; }
    /// <summary>Most options per prompt.</summary>
    public int MaxOptions { get; }

    private SpanScoringRunner(CompiledModel compiled, int maxTokens, int maxQuestions, int maxOptions)
    {
        _compiled = compiled;
        var g = compiled.Graph;
        _tokens = g.Input(InputRole.TokenIds);
        _positions = g.Input(InputRole.Positions);
        _rowSpans = g.Inputs.FirstOrDefault(v => v.Input!.Role == InputRole.RowSpans);
        _seqSpans = g.Inputs.FirstOrDefault(v => v.Input!.Role == InputRole.SequenceSpans);
        _positionAxes = (int)_positions.Shape[-1].Fixed;
        _stateful = g.States.Any();
        _embeddings = g.TryInput(InputRole.Embeddings);
        _mask = g.TryInput(InputRole.EmbeddingMask);
        _hidden = _embeddings is null ? 0 : (int)_embeddings.Shape[-1].Fixed;
        _questions = g.Input(InputRole.QuestionSpans);
        _options = g.Input(InputRole.OptionSpans);
        MaxTokens = maxTokens;
        MaxQuestions = maxQuestions;
        MaxOptions = maxOptions;
    }

    /// <summary>Whether prompts may carry image rows (<see cref="SpanPrompt.Media"/>).</summary>
    public bool TakesImages => _embeddings is not null && _mask is not null;

    /// <summary>Width of an embedding row (the model's hidden size), 0 without <see cref="TakesImages"/>.</summary>
    public int EmbeddingWidth => _hidden;

    /// <summary>
    /// The graph a runner compiles for <paramref name="def"/>: <see cref="WellKnown.ScoreSpansMultimodalGraph"/> when the model has one, else
    /// <see cref="WellKnown.ScoreSpansGraph"/>.
    /// </summary>
    public static string GraphName(ModelDefinition def)
        => def.Graphs.ContainsKey(WellKnown.ScoreSpansMultimodalGraph) ? WellKnown.ScoreSpansMultimodalGraph : WellKnown.ScoreSpansGraph;

    /// <summary>Compiles the span scoring graph of <paramref name="def"/> (<see cref="GraphName"/>).</summary>
    public static SpanScoringRunner Compile(ModelDefinition def, Tasks.TaskLoadOptions o, int maxQuestions, int maxOptions,
        Func<IComputeDevice, ICompilationCache?> cacheFor, CancellationToken cancellationToken)
    {
        var sw = Stopwatch.StartNew();
        string name = GraphName(def);
        var compiled = CompiledModel.Compile(def.Graph(name), new PlacementOptions
        {
            Devices = [.. o.Devices],
            Fallback = o.Fallback,
            DeviceReserveBytes = o.DeviceReserveBytes ?? PlacementOptions.DefaultReserveFor(o.Devices),
            SegmentReserveBytes = o.PlacementSegmentReserveBytes(),
            SplitExperts = o.PlacementSplitExperts(),
            ReproducibleSplitDecode = o.Experts.ReproducibleDecode,
            Compile = new CompileOptions
            {
                MaxTokens = o.MaxBatchTokens,
                ContextLength = def.Graph(name).States.Any() ? o.MaxBatchTokens : 1,
                SymbolBounds = new Dictionary<string, long>
                {
                    [WellKnown.SequenceSymbol] = 1, [WellKnown.QuestionSymbol] = maxQuestions, [WellKnown.OptionSymbol] = maxOptions,
                },
                DisabledFeatures = o.CompileDisabledFeatures(),
                MatrixPrecision = o.CompileMatrixPrecision(),
                SegmentTiming = o.SegmentTiming,
                CacheFor = cacheFor,
                TimingLog = o.CompileTimingLog(),
                WeightWarmup = o.EffectiveWeightWarmup(),
                CancellationToken = cancellationToken,
            },
        });
        o.Log?.Invoke($"Compiled '{name}' for {o.MaxBatchTokens} tokens, {maxQuestions} questions, {maxOptions} options in {sw.ElapsedMilliseconds} ms\n{compiled.Plan.Describe()}");
        return new SpanScoringRunner(compiled, o.MaxBatchTokens, maxQuestions, maxOptions);
    }

    /// <summary>The score of every option of <paramref name="prompt"/> (validated by the caller).</summary>
    /// <exception cref="ArgumentException">The prompt exceeds the compiled limits.</exception>
    public float[] Run(SpanPrompt prompt)
    {
        int n = prompt.Tokens.Length;
        if (n > MaxTokens || prompt.Questions.Count > MaxQuestions || prompt.Options.Count > MaxOptions)
        {
            throw new ArgumentException($"The prompt has {n} tokens, {prompt.Questions.Count} questions and {prompt.Options.Count} options; at most "
                + $"{MaxTokens}, {MaxQuestions} and {MaxOptions} fit.");
        }

        var media = prompt.Media;
        if (media is not null && (!TakesImages || media.Positions.Length != n * _positionAxes || media.Embeddings.Length != (long)n * _hidden
            || media.Mask.Length != n))
        {
            throw new ArgumentException(TakesImages
                ? $"The image rows do not fit the prompt: {n} rows with {_positionAxes} position axes and {_hidden}-wide embeddings."
                : "This model's span scoring graph takes no image rows.");
        }

        // Text positions; of several rope axes (M-RoPE) the first three carry the position.
        var positions = media?.Positions ?? new int[n * _positionAxes];
        var rows = new int[n * 2];
        for (int t = 0; t < n; t++)
        {
            for (int a = 0; a < _positionAxes && media is null; a++)
            {
                positions[t * _positionAxes + a] = a < 3 ? t : 0;
            }

            rows[t * 2 + 1] = n;
        }

        // The options of a question are consecutive (checked by SpanPrompt.Validate).
        var questions = new int[prompt.Questions.Count * 6];
        for (int i = 0; i < prompt.Questions.Count; i++)
        {
            var q = prompt.Questions[i];
            questions[i * 6] = q.Start;
            questions[i * 6 + 1] = q.Length;
            questions[i * 6 + 2] = (int)q.Kind;
            questions[i * 6 + 4] = -1;
        }

        for (int i = 0; i < prompt.Options.Count; i++)
        {
            int q = prompt.Options[i].Question * 6;
            if (questions[q + 4] < 0)
            {
                questions[q + 4] = i;
            }

            questions[q + 5]++;
        }

        var options = new int[prompt.Options.Count * 3];
        for (int i = 0; i < prompt.Options.Count; i++)
        {
            var op = prompt.Options[i];
            options[i * 3] = op.Start;
            options[i * 3 + 1] = op.Length;
            options[i * 3 + 2] = op.Question;
        }

        _compiled.SetInput<int>(_tokens, prompt.Tokens.Span);
        _compiled.SetInput<int>(_positions, positions);
        if (TakesImages)
        {
            if (media is null && _zeroMask.Length < n)
            {
                // Text prompts: no image rows (token embeddings only).
                _zeroMask = new float[n];
                _zeroEmbeddings = new float[(long)n * _hidden];
            }

            _compiled.SetInput<float>(_embeddings!, media is null ? _zeroEmbeddings.AsSpan(0, n * _hidden) : media.Embeddings);
            _compiled.SetInput<float>(_mask!, media is null ? _zeroMask.AsSpan(0, n) : media.Mask);
        }
        if (_rowSpans is not null)
        {
            _compiled.SetInput<int>(_rowSpans, rows);
        }

        if (_seqSpans is not null)
        {
            _compiled.SetInput<int>(_seqSpans, [0, n]);
        }

        _compiled.SetInput<int>(_questions, questions);
        _compiled.SetInput<int>(_options, options);
        _run.Symbols[WellKnown.TokenSymbol] = n;
        _run.Symbols[WellKnown.SequenceSymbol] = 1;
        _run.Symbols[WellKnown.QuestionSymbol] = prompt.Questions.Count;
        _run.Symbols[WellKnown.OptionSymbol] = prompt.Options.Count;
        if (_stateful)
        {
            _compiled.ResetState();
            _run.Scalars[WellKnown.PastScalar] = 0;
        }

        _compiled.Run(_run);
        var scores = new float[prompt.Options.Count];
        _compiled.GetOutput<float>(WellKnown.ScoresOutput, scores);
        return scores;
    }

    /// <summary>Releases the compiled graph.</summary>
    public void Dispose() => _compiled.Dispose();
}
