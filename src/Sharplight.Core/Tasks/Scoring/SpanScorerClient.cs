using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Scoring;

/// <summary>
/// The built-in <see cref="ISpanScorer"/>: compiles the model's <see cref="WellKnown.ScoreSpansGraph"/> for one prompt of up to
/// <see cref="TaskLoadOptions.MaxBatchTokens"/> tokens, <see cref="DefaultMaxQuestions"/> questions and <see cref="DefaultMaxOptions"/> options.
/// </summary>
internal sealed class SpanScorerClient : ISpanScorer
{
    /// <summary>Most questions per prompt the graph is compiled for.</summary>
    internal const int DefaultMaxQuestions = 64;

    /// <summary>Most options per prompt the graph is compiled for (all questions together).</summary>
    internal const int DefaultMaxOptions = 512;

    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly SpanScoringRunner _runner;
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>Compiles the span scoring graph of <paramref name="model"/> onto its devices.</summary>
    /// <param name="model">The loaded decision model; the client does not own it.</param>
    /// <exception cref="NotSupportedException">The model has no span scoring head.</exception>
    public SpanScorerClient(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.ScoreSpansGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.ScoreSpansGraph}' graph (no span scoring head).");
        }

        _tokenizer = model.CreateTokenizer();
        _runner = SpanScoringRunner.Compile(def, model.Options, DefaultMaxQuestions, DefaultMaxOptions, model.Artifacts.For, model.CancellationToken);
        Metadata = new TaskClientMetadata(ModelKinds.SpanScoring, def.Name, def.Architecture);
        DecisionFormat = DecisionPrompts.ForSpanHead(def.Properties.TryGetValue(WellKnown.SpanHeadType, out var head) ? head as string : null);
        DecisionCalibration = DecisionCalibration.FromProperties(def.Properties);
    }

    public TaskClientMetadata Metadata { get; }

    public DecisionPromptFormat? DecisionFormat { get; }

    public DecisionCalibration DecisionCalibration { get; }

    public int MaxPromptTokens => _runner.MaxTokens;

    public int MaxQuestions => _runner.MaxQuestions;

    public int MaxOptions => _runner.MaxOptions;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <summary>
    /// Tokenizes <paramref name="segments"/> one by one (BOS first when the tokenizer adds one) and marks the question and option segments as
    /// spans (see <see cref="ISpanScorer.ScoreAsync"/>).
    /// </summary>
    /// <param name="segments">The prompt, segment by segment.</param>
    /// <param name="parseSpecial">Whether special-token text in the segments becomes the special token.</param>
    /// <exception cref="ArgumentException">A segment is empty after tokenization, or the spans are invalid.</exception>
    internal SpanPrompt Encode(IReadOnlyList<PromptSegment> segments, bool parseSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(segments);
        var tokens = new List<int>();
        if (_tokenizer.AddBos && _tokenizer.BosId is { } bos)
        {
            tokens.Add(bos);
        }

        var questions = new List<SpanQuestion>();
        var options = new List<SpanOption>();
        var pending = new List<int>();   // options seen before the first question
        foreach (var s in segments)
        {
            ArgumentNullException.ThrowIfNull(s, nameof(segments));
            var ids = _tokenizer.Encode(s.Text, addSpecial: false, parseSpecial: parseSpecial);
            if (s.Role != PromptSegmentRole.Text && ids.Length == 0)
            {
                throw new ArgumentException($"The {s.Role.ToString().ToLowerInvariant()} segment \"{s.Text}\" has no tokens.");
            }

            if (s.Role == PromptSegmentRole.Question)
            {
                questions.Add(new SpanQuestion(tokens.Count, ids.Length, s.Kind));
                foreach (int i in pending)
                {
                    options[i] = options[i] with { Question = questions.Count - 1 };
                }

                pending.Clear();
            }
            else if (s.Role == PromptSegmentRole.Option)
            {
                if (questions.Count == 0)
                {
                    pending.Add(options.Count);
                }

                options.Add(new SpanOption(tokens.Count, ids.Length, Math.Max(0, questions.Count - 1)));
            }

            tokens.AddRange(ids);
        }

        var prompt = new SpanPrompt(tokens.ToArray(), questions, options);
        prompt.Validate();
        return prompt;
    }

    public Task<SpanScoringResult> ScoreAsync(IReadOnlyList<PromptSegment> segments, SpanScoringOptions? options = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var prompt = Encode(segments, options?.ParseSpecialTokens ?? true);
        return BackgroundCompute.RunAsync(_gate, () => Score(prompt), cancellationToken);
    }

    /// <summary>Scores the options of a tokenized prompt (validated); one forward pass over the whole prompt. Callers hold the gate.</summary>
    /// <exception cref="ArgumentException">The prompt exceeds the compiled limits.</exception>
    internal SpanScoringResult Score(SpanPrompt prompt)
    {
        var scores = _runner.Run(prompt);
        return new SpanScoringResult(scores, [.. prompt.Options.Select(o => o.Question)], prompt.Tokens.Length);
    }

    public void Dispose()
    {
        _runner.Dispose();
        _gate.Dispose();
    }
}
