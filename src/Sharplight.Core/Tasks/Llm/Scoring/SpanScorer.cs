using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Scoring;

/// <summary>
/// Runs decision models: a prompt holds questions and their options, and the model's span scoring head gives every option a score (see
/// <see cref="WellKnown.ScoreSpansGraph"/>). Like a reranker it scores rather than generates, but it reads the question and option spans of
/// one prompt instead of (query, document) pairs, so a question's options see each other and the shared context. The prompt is given as
/// <see cref="PromptSegment"/>s (each tokenized on its own, in the model's prompt format) or already tokenized as a <see cref="SpanPrompt"/>.
/// Thread-safe (calls are serialized).
/// </summary>
/// <example>
/// <code>
/// using var scorer = new SpanScorer(TaskModel.Load(loader, new SpanScorerLoadOptions { ModelPath = "Decision-2.0-Kai-0.6B.gguf", Devices = [new DeviceSlot { Device = gpu }] }));
/// var result = scorer.Score([
///     new PromptSegment("Context:\nThe ticket says the app crashes on start.\n\nTask type: choice\nQuestion:\nWhich team?\nOptions:"),
///     new PromptSegment("\n<option>\n"), new PromptSegment("{\"description\":\"Mobile\",\"key\":\"mobile\"}\n</option>", PromptSegmentRole.Option),
///     new PromptSegment("\n<option>\n"), new PromptSegment("{\"description\":\"Billing\",\"key\":\"billing\"}\n</option>", PromptSegmentRole.Option),
///     new PromptSegment("\n\nSelect the single option best supported by the context and instructions.\nDecision:", PromptSegmentRole.Question),
/// ]);
/// int best = result.Best(question: 0);
/// </code>
/// </example>
public sealed class SpanScorer : IDisposable
{
    private readonly SpanScoringRunner _runner;
    private readonly bool _leaveOpen;
    private readonly Lock _lock = new();

    /// <summary>
    /// Compiles the span scoring graph of a loaded decision model (GGUF file, Hugging Face directory, ... loaded with
    /// <see cref="TaskModel.Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>, ideally with <see cref="SpanScorerLoadOptions"/>:
    /// <see cref="TaskLoadOptions.MaxBatchTokens"/> bounds the prompt length).
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="leaveOpen"><see langword="false"/> (the default): disposing the scorer disposes <paramref name="model"/>.</param>
    /// <exception cref="NotSupportedException">The model has no span scoring head.</exception>
    public SpanScorer(TaskModel model, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(model);
        var def = model.Definition;
        try
        {
            if (!def.Graphs.ContainsKey(WellKnown.ScoreSpansGraph))
            {
                throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.ScoreSpansGraph}' graph (no span scoring head).");
            }

            Tokenizer = model.CreateTokenizer();
            var options = model.Options as SpanScorerLoadOptions ?? new SpanScorerLoadOptions();
            _runner = SpanScoringRunner.Compile(def, model.Options, options.MaxQuestions, options.MaxOptions, model.Artifacts.For, model.CancellationToken);
        }
        catch
        {
            // The scorer owns the model unless told otherwise: one that cannot be created releases it.
            if (!leaveOpen)
            {
                model.Dispose();
            }

            throw;
        }

        Model = model;
        _leaveOpen = leaveOpen;
        Definition = def;
        Name = def.Name;
        HeadType = def.Property(WellKnown.SpanHeadType, "");
    }

    /// <summary>The loaded model (owner of the weights and of the compilation artifacts, <see cref="TaskModel.Artifacts"/>).</summary>
    public TaskModel Model { get; }

    /// <summary>The model's definition (graphs, weights, metadata).</summary>
    public ModelDefinition Definition { get; }
    /// <summary>The model's tokenizer.</summary>
    public ITokenizer Tokenizer { get; }
    /// <summary>Model name from the file metadata.</summary>
    public string Name { get; }
    /// <summary>The head type (<see cref="WellKnown.SpanHeadType"/>), e.g. "endpoint".</summary>
    public string HeadType { get; }
    /// <summary>Longest prompt in tokens.</summary>
    public int MaxPromptTokens => _runner.MaxTokens;

    /// <summary>
    /// Tokenizes <paramref name="segments"/> one by one (BOS first when the tokenizer adds one) and marks the question and option segments as
    /// spans; an option belongs to the last question before it, or to the first question after it when it comes before any question (a prompt
    /// that lists the options before the question, such as Decision 2.0's).
    /// </summary>
    /// <param name="segments">The prompt, segment by segment.</param>
    /// <param name="parseSpecial">
    /// Whether special-token text (e.g. <c>&lt;|im_start|&gt;</c>) in the segments becomes the special token, as Hugging Face tokenizers do by default
    /// and the reference encoders of decision models expect. Pass false for untrusted text.
    /// </param>
    /// <exception cref="ArgumentException">A segment is empty after tokenization, or the spans are invalid.</exception>
    public SpanPrompt Encode(IReadOnlyList<PromptSegment> segments, bool parseSpecial = true)
    {
        var tokens = new List<int>();
        if (Tokenizer.AddBos && Tokenizer.BosId is { } bos)
        {
            tokens.Add(bos);
        }

        var questions = new List<SpanQuestion>();
        var options = new List<SpanOption>();
        var pending = new List<int>();   // options seen before the first question
        foreach (var s in segments)
        {
            var ids = Tokenizer.Encode(s.Text, addSpecial: false, parseSpecial: parseSpecial);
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

    /// <summary>Scores the options of the prompt given as segments (see <see cref="Encode"/>).</summary>
    public SpanScoreResult Score(IReadOnlyList<PromptSegment> segments) => Score(Encode(segments));

    /// <summary>Scores the options of a tokenized prompt; one forward pass over the whole prompt.</summary>
    /// <exception cref="ArgumentException">The spans are invalid or the prompt exceeds the compiled limits.</exception>
    public SpanScoreResult Score(SpanPrompt prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        prompt.Validate();
        float[] scores;
        lock (_lock)
        {
            scores = _runner.Run(prompt);
        }

        return new SpanScoreResult(scores, [.. prompt.Options.Select(o => o.Question)], prompt.Tokens.Length);
    }

    /// <summary>Releases the compiled graph and, unless the scorer was created with <c>leaveOpen: true</c>, the model.</summary>
    public void Dispose()
    {
        _runner.Dispose();
        if (!_leaveOpen)
        {
            Model.Dispose();
        }
    }
}
