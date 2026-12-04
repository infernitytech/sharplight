using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Llm;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Scoring;

/// <summary>
/// The built-in <see cref="ISpanScorer"/>: compiles the model's <see cref="WellKnown.ScoreSpansGraph"/> for one prompt of up to
/// <see cref="TaskLoadOptions.MaxBatchTokens"/> tokens, <see cref="DefaultMaxQuestions"/> questions and <see cref="DefaultMaxOptions"/> options.
/// A model with a vision tower and a <see cref="WellKnown.ScoreSpansMultimodalGraph"/> (Clef-Flash) takes images: the vision encoder is
/// compiled at the first image, and the model's image prompt layout (<see cref="IMultimodalArchitecture"/>) expands each placeholder into the
/// image's rows with their M-RoPE positions.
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
    private readonly IMultimodalArchitecture? _multimodal;
    private VisionEncoder? _vision;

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
        if (_runner.TakesImages && def.Graphs.ContainsKey(WellKnown.VisionEncodeGraph) && model.Architectures.TryFindMultimodal(def.Architecture, out var multimodal))
        {
            _multimodal = multimodal;
        }
    }

    public bool SupportsImages => _multimodal is not null;

    public TaskClientMetadata Metadata { get; }

    public DecisionPromptFormat? DecisionFormat { get; }

    public DecisionCalibration DecisionCalibration { get; }

    public int MaxPromptTokens => _runner.MaxTokens;

    public int MaxQuestions => _runner.MaxQuestions;

    public int MaxOptions => _runner.MaxOptions;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Scores a two-option prompt (#1468): the first run of the span scoring graph happens at load (the vision tower of <see cref="ScoreWithImagesAsync"/> still compiles on its first image request).</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => ScoreAsync([new PromptSegment("Answer:", PromptSegmentRole.Question), new PromptSegment(" yes", PromptSegmentRole.Option), new PromptSegment(" no", PromptSegmentRole.Option)], null, cancellationToken);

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
            var ids = _tokenizer.Encode(s.Text, addSpecial: false, parseSpecial: parseSpecial || s.Role == PromptSegmentRole.Media);
            if (s.Role is PromptSegmentRole.Question or PromptSegmentRole.Option && ids.Length == 0)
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

    public Task<SpanScoringResult> ScoreWithImagesAsync(IReadOnlyList<PromptSegment> segments, IReadOnlyList<RgbImage> images, SpanScoringOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(images);
        if (images.Count == 0)
        {
            return ScoreAsync(segments, options, cancellationToken);
        }

        if (_multimodal is null)
        {
            throw new NotSupportedException($"Model '{Metadata.ModelName}' takes no images (no vision tower, or no span scoring graph with image rows).");
        }

        foreach (var image in images)
        {
            ArgumentNullException.ThrowIfNull(image, nameof(images));
            image.Validate();
        }

        cancellationToken.ThrowIfCancellationRequested();
        var prompt = Encode(segments, options?.ParseSpecialTokens ?? true);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            _vision ??= CompileVision();
            var preprocessed = images.Select(_vision.Preprocess).ToList();
            var assembled = Assemble(prompt, preprocessed, i => _vision.EncodeToArray(preprocessed[i]), _vision.EmbeddingSize);
            return Score(assembled);
        }, cancellationToken);
    }

    private VisionEncoder CompileVision()
    {
        var o = _model.Options;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var vision = VisionEncoder.Create(_model.Definition, [.. o.Devices], o.Fallback, null, o.CompileDisabledFeatures(), _model.Artifacts.For, _multimodal,
            o.CompileMatrixPrecision(), _model.CancellationToken, _model.BufferPool);
        o.Log?.Invoke($"Compiled '{WellKnown.VisionEncodeGraph}' (up to {vision.MaxPatches / vision.Parameters.MergeUnit} image tokens) in {sw.ElapsedMilliseconds} ms");
        return vision;
    }

    /// <summary>
    /// Lays the images of a tokenized prompt out as the model's image prompt does (<see cref="IMultimodalArchitecture.Assemble(MultimodalContext, ReadOnlySpan{int}, IReadOnlyList{PreprocessedImage}, int)"/>):
    /// every placeholder becomes its image's rows; the spans move with their text rows.
    /// </summary>
    /// <param name="prompt">The text prompt (<see cref="Encode"/>).</param>
    /// <param name="images">The preprocessed images, in placeholder order.</param>
    /// <param name="encode">Encodes image i: [rows, <paramref name="width"/>] row-major.</param>
    /// <param name="width">Width of an embedding row (the language model's hidden size).</param>
    /// <returns>The prompt over the rows, with <see cref="SpanPrompt.Media"/>.</returns>
    /// <exception cref="ArgumentException">The placeholders and images differ in number, or the embedding width is not the graph's.</exception>
    /// <exception cref="NotSupportedException">The layout does not keep the text tokens in order (not a placeholder-expanding layout).</exception>
    internal SpanPrompt Assemble(SpanPrompt prompt, IReadOnlyList<PreprocessedImage> images, Func<int, float[]> encode, int width)
    {
        if (width != _runner.EmbeddingWidth)
        {
            throw new ArgumentException($"The vision encoder gives {width}-wide rows; the span scoring graph takes {_runner.EmbeddingWidth}.", nameof(width));
        }

        var context = new MultimodalContext(_model.Definition, LookupToken) { EncodeText = text => _tokenizer.Encode(text, addSpecial: false, parseSpecial: false) };
        var tokens = prompt.Tokens.Span;
        var layout = _multimodal!.Assemble(context, tokens, images, 0);
        string placeholder = VisionParameters.Of(_model.Definition)?.ImageToken ?? VisionParameters.DefaultImageToken;
        int imageToken = context.RequireToken(placeholder);

        // Row of every text token: the text rows keep the token order.
        var rowOf = new int[tokens.Length + 1];
        int r = 0;
        for (int t = 0; t < tokens.Length; t++)
        {
            if (tokens[t] == imageToken)
            {
                rowOf[t] = r;
                while (r < layout.Length && layout.ImageIndex[r] >= 0)
                {
                    r++;
                }

                continue;
            }

            while (r < layout.Length && layout.ImageIndex[r] >= 0)
            {
                r++;
            }

            if (r >= layout.Length || layout.Tokens[r] != tokens[t])
            {
                throw new NotSupportedException("The model's image prompt layout does not keep the prompt's text in order; span scoring with images needs one that does.");
            }

            rowOf[t] = r++;
        }

        rowOf[tokens.Length] = layout.Length;
        int Row(int start) => rowOf[start];
        int Length(int start, int length) => rowOf[start + length - 1] - rowOf[start] + 1;

        var rows = new int[layout.Length];
        var mask = new float[layout.Length];
        var embeddings = new float[(long)layout.Length * width];
        var encoded = new float[images.Count][];
        for (int i = 0; i < layout.Length; i++)
        {
            int image = layout.ImageIndex[i];
            if (image < 0)
            {
                rows[i] = layout.Tokens[i];
                continue;
            }

            var e = encoded[image] ??= encode(image);
            rows[i] = imageToken;
            mask[i] = 1f;
            e.AsSpan(layout.ImageRow[i] * width, width).CopyTo(embeddings.AsSpan(i * width, width));
        }

        var assembled = new SpanPrompt(rows,
            [.. prompt.Questions.Select(q => q with { Start = Row(q.Start), Length = Length(q.Start, q.Length) })],
            [.. prompt.Options.Select(o => o with { Start = Row(o.Start), Length = Length(o.Start, o.Length) })])
        {
            Media = new SpanPromptMedia(layout.Positions, embeddings, mask),
        };
        assembled.Validate();
        return assembled;
    }

    // A layout's tokens may be plain vocabulary entries under another spelling.
    private int? LookupToken(string text)
        => _tokenizer.TokenId(text) ?? (_tokenizer.Encode(text, addSpecial: false) is [var id] ? id : null);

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
        _vision?.Dispose();
        _gate.Dispose();
    }
}
