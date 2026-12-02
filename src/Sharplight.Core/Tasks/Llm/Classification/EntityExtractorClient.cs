using System.Globalization;
using System.Text;
using Sharplight.Graph;
using Sharplight.Llm.Embeddings;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Classification;

/// <summary>
/// The built-in <see cref="IEntityExtractor"/> for GLiNER span models: builds GLiNER's prompt (<c>[CLS] &lt;&lt;ENT&gt;&gt; type1 … &lt;&lt;SEP&gt;&gt;
/// word1 … [SEP]</c>, every type and word tokenized on its own), runs the <see cref="WellKnown.ExtractEntitiesGraph"/> once per word window with
/// the rows of the words' first tokens, of the types and every candidate span, and decodes the sigmoid scores greedily (<c>gliner</c>'s
/// <c>SpanDecoder</c> with <c>greedy_search</c>). Token-level models (span mode "token_level") score every word as start / end / inside of each
/// type instead, and spans are assembled on the host (<c>TokenDecoder</c>, <see cref="DecodeTokens"/>).
/// </summary>
internal sealed class EntityExtractorClient : IEntityExtractor
{
    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly EncoderInputLayout _layout;
    private readonly CompiledModel _compiled;
    private readonly Value _tokens, _positions, _rowSpans, _seqSpans, _wordRows, _typeRows;
    private readonly Value? _types, _spans;
    private readonly int _axes, _embeddingRows, _entityToken, _separatorToken, _typeCapacity;
    private readonly bool _embedEntityToken;
    private readonly RunParameters _run = new();
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>Compiles the entity extraction graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no entity extraction head.</exception>
    public EntityExtractorClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.ExtractEntitiesGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.ExtractEntitiesGraph}' graph (no GLiNER head).");
        }

        var md = def.SourceMetadata;
        string splitter = md.TryGetValue(CanonicalKeys.GlinerWordSplitter, out var ws) && ws is string s ? s : "whitespace";
        if (splitter != "whitespace")
        {
            throw new NotSupportedException($"GLiNER word splitter '{splitter}' is not supported (whitespace).");
        }

        _tokenizer = model.CreateTokenizer();
        _layout = new EncoderInputLayout(def, _tokenizer);
        _entityToken = Int(md, CanonicalKeys.GlinerEntityTokenId);
        _separatorToken = Int(md, CanonicalKeys.GlinerSeparatorTokenId);
        _embedEntityToken = !md.TryGetValue(CanonicalKeys.GlinerEmbedEntityToken, out var ee) || Convert.ToBoolean(ee, CultureInfo.InvariantCulture);
        TokenLevel = md.TryGetValue(CanonicalKeys.GlinerSpanMode, out var sm) && sm is string mode && mode == "token_level";
        MaxSequenceLength = PackedModelLoadOptions.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        int maxWords = md.TryGetValue(CanonicalKeys.GlinerMaxWords, out var mw) ? Convert.ToInt32(mw, CultureInfo.InvariantCulture) : 384;
        MaxWords = Math.Max(1, Math.Min(maxWords, MaxSequenceLength - 4));
        // Token-level spans are bounded by the window only (TokenDecoder has no width limit).
        MaxEntityWords = TokenLevel ? MaxWords : Int(md, CanonicalKeys.GlinerMaxWidth);
        var symbols = new Dictionary<string, long>
        {
            [WellKnown.SequenceSymbol] = 1,
            [WellKnown.EntityWordSymbol] = MaxWords,
        };
        if (!TokenLevel)
        {
            symbols[WellKnown.EntitySpanSymbol] = (long)MaxWords * MaxEntityWords;
        }

        _compiled = model.Compile(def.Graph(WellKnown.ExtractEntitiesGraph), symbols, MaxSequenceLength, contextLength: 1);
        var g = _compiled.Graph;
        _tokens = g.Input(InputRole.TokenIds);
        _positions = g.Input(InputRole.Positions);
        _rowSpans = g.Input(InputRole.RowSpans);
        _seqSpans = g.Input(InputRole.SequenceSpans);
        _types = g.TryInput(InputRole.TokenTypes);
        _wordRows = Named(g, WellKnown.EntityWordRowsInput);
        _typeRows = Named(g, WellKnown.EntityTypeRowsInput);
        _spans = TokenLevel ? null : Named(g, WellKnown.EntitySpansInput);
        _axes = (int)_positions.Shape[-1].Fixed;
        _typeCapacity = (int)_typeRows.Shape[0].Fixed;
        _embeddingRows = TokenEmbeddingRows.Of(g);
        Metadata = new TaskClientMetadata(ModelKinds.EntityExtraction, def.Name, def.Architecture);
    }

    private static int Int(IReadOnlyDictionary<string, object> md, string key)
        => md.TryGetValue(key, out var v) ? Convert.ToInt32(v, CultureInfo.InvariantCulture) : throw new NotSupportedException($"The model has no '{key}'.");

    private static Value Named(ComputeGraph g, string name)
        => g.Inputs.FirstOrDefault(v => v.Name == name) ?? throw new NotSupportedException($"The '{WellKnown.ExtractEntitiesGraph}' graph has no input '{name}'.");

    public TaskClientMetadata Metadata { get; }

    /// <summary>Whether the model scores words (span mode "token_level": start / end / inside per type) rather than spans.</summary>
    internal bool TokenLevel { get; }

    public int MaxEntityWords { get; }

    public int MaxEntityTypes => _typeCapacity;

    public int MaxWords { get; }

    public int MaxSequenceLength { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    public Task<IReadOnlyList<EntityExtraction>> ExtractAsync(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(entityTypes);
        cancellationToken.ThrowIfCancellationRequested();
        options ??= new EntityExtractionOptions();
        var prompt = Prompt(entityTypes);
        foreach (var text in texts)
        {
            ArgumentNullException.ThrowIfNull(text, nameof(texts));
        }

        return BackgroundCompute.RunAsync<IReadOnlyList<EntityExtraction>>(_gate,
            () => [.. texts.Select(t => Extract(t, entityTypes, prompt, options))], cancellationToken);
    }

    /// <summary>The prompt tokens of the entity types and the row (counted after the leading special token) embedding each type.</summary>
    private (int[] Tokens, int[] TypeRows) Prompt(IReadOnlyList<string> entityTypes)
    {
        if (entityTypes.Count == 0)
        {
            throw new ArgumentException("At least one entity type is needed.", nameof(entityTypes));
        }

        if (entityTypes.Count > _typeCapacity)
        {
            throw new ArgumentException($"At most {_typeCapacity} entity types fit one request, got {entityTypes.Count}.", nameof(entityTypes));
        }

        var tokens = new List<int>();
        var rows = new int[entityTypes.Count];
        for (int i = 0; i < entityTypes.Count; i++)
        {
            if (string.IsNullOrEmpty(entityTypes[i]))
            {
                throw new ArgumentException("Entity types must not be empty.", nameof(entityTypes));
            }

            rows[i] = tokens.Count + (_embedEntityToken ? 0 : 1);
            tokens.Add(_entityToken);
            tokens.AddRange(_tokenizer.Encode(entityTypes[i], addSpecial: false, parseSpecial: false));
        }

        tokens.Add(_separatorToken);
        if (tokens.Count + 3 > MaxSequenceLength)
        {
            throw new ArgumentException($"The entity types take {tokens.Count} tokens; with the text at most {MaxSequenceLength} fit one pass.", nameof(entityTypes));
        }

        return ([.. tokens], rows);
    }

    private EntityExtraction Extract(string text, IReadOnlyList<string> entityTypes, (int[] Tokens, int[] TypeRows) prompt, EntityExtractionOptions options)
    {
        var words = SplitWords(text);
        var wordTokens = words.Select(w => _tokenizer.Encode(text.Substring(w.Start, w.End - w.Start), addSpecial: false, parseSpecial: false)).ToList();
        var entities = new List<ExtractedEntity>();
        int tokenCount = 0;
        int first = 0;
        do
        {
            // The longest window of words from `first` that fits the word and token limits (at least one word).
            int room = MaxSequenceLength - _layout.SingleSpecials - prompt.Tokens.Length;
            int last = first;
            int used = 0;
            while (last < words.Count && last - first < MaxWords && (last == first || used + wordTokens[last].Length <= room))
            {
                used += wordTokens[last].Length;
                last++;
            }

            var window = wordTokens.GetRange(first, last - first);
            if (used > room)
            {
                // One word longer than the room: read its first tokens (the word row is its first token anyway).
                window[0] = window[0][..room];
            }

            var scored = Run(prompt, window, out var sequence, out _);
            tokenCount += sequence.Length;
            for (int i = 0; i < scored.Length; i++)
            {
                scored[i] = 1f / (1f + MathF.Exp(-scored[i]));
            }

            var decoded = TokenLevel ? DecodeTokens(scored, last - first, entityTypes.Count, options) : Decode(scored, last - first, entityTypes.Count, options);
            foreach (var span in decoded)
            {
                int start = words[first + span.Start].Start;
                int end = words[first + span.End].End;
                entities.Add(new ExtractedEntity(entityTypes[span.Type], span.Score, text[start..end], start, end));
            }

            first = last;
        }
        while (first < words.Count);

        return new EntityExtraction(entities, tokenCount);
    }

    /// <summary>
    /// The prompt tokens, word rows and span logits [spans, types] (spans in start, width order; token-level models: [words, types, 3], start /
    /// end / inside) of <paramref name="text"/> read as one window (the reference check of the tests).
    /// </summary>
    /// <exception cref="ArgumentException">The text does not fit one window.</exception>
    internal (int[] Tokens, int[] WordRows, float[] Logits) Logits(string text, IReadOnlyList<string> entityTypes)
    {
        var prompt = Prompt(entityTypes);
        var words = SplitWords(text).Select(w => _tokenizer.Encode(text.Substring(w.Start, w.End - w.Start), addSpecial: false, parseSpecial: false)).ToList();
        if (words.Count > MaxWords || prompt.Tokens.Length + words.Sum(w => w.Length) + _layout.SingleSpecials > MaxSequenceLength)
        {
            throw new ArgumentException("The text does not fit one window.", nameof(text));
        }

        var logits = Run(prompt, words, out var tokens, out var wordRows);
        return (tokens, wordRows, logits);
    }

    /// <summary>
    /// Runs one window: the logit of every candidate span (in start, width order) for every type; token-level models: the start, end and inside
    /// logits of every word and type ([words, types, 3]).
    /// </summary>
    private float[] Run((int[] Tokens, int[] TypeRows) prompt, List<int[]> words, out int[] tokens, out int[] rowsOfWords)
    {
        var body = new List<int>(prompt.Tokens);
        var wordRows = new int[Math.Max(1, words.Count)];
        for (int w = 0; w < words.Count; w++)
        {
            // A word without tokens (nothing left after normalization) reads the next row, where GLiNER reads a zero vector.
            wordRows[w] = 1 + body.Count;
            body.AddRange(words[w]);
        }

        var sequence = _layout.Single(body.ToArray());
        int n = sequence.Tokens.Length;
        tokens = sequence.Tokens;
        for (int w = 0; w < words.Count; w++)
        {
            wordRows[w] = Math.Min(wordRows[w], n - 1);
        }

        rowsOfWords = wordRows[..words.Count];
        if (words.Count == 0)
        {
            return [];
        }

        TokenEmbeddingRows.Check(sequence.Tokens, _embeddingRows, "texts");
        var spans = new List<int>();
        int k = TokenLevel ? 0 : MaxEntityWords;
        for (int s = 0; s < words.Count; s++)
        {
            for (int width = 0; width < k && s + width < words.Count; width++)
            {
                spans.Add(s);
                spans.Add(s + width);
            }
        }

        var positions = new int[n * _axes];
        var rows = new int[n * 2];
        for (int t = 0; t < n; t++)
        {
            positions.AsSpan(t * _axes, Math.Min(_axes, 3)).Fill(t);
            rows[t * 2 + 1] = n;
        }

        _compiled.SetInput<int>(_tokens, sequence.Tokens);
        _compiled.SetInput<int>(_positions, positions);
        if (_types is not null)
        {
            _compiled.SetInput<int>(_types, sequence.TokenTypes ?? new int[n]);
        }

        _compiled.SetInput<int>(_rowSpans, rows);
        _compiled.SetInput<int>(_seqSpans, [0, n]);
        _compiled.SetInput<int>(_wordRows, wordRows);
        var typeRows = new int[_typeCapacity];
        for (int t = 0; t < prompt.TypeRows.Length; t++)
        {
            typeRows[t] = prompt.TypeRows[t] + 1;
        }

        _compiled.SetInput<int>(_typeRows, typeRows);
        int count = TokenLevel ? words.Count : spans.Count / 2;
        int types = prompt.TypeRows.Length;
        _run.Symbols[WellKnown.TokenSymbol] = n;
        _run.Symbols[WellKnown.SequenceSymbol] = 1;
        _run.Symbols[WellKnown.EntityWordSymbol] = words.Count;
        if (_spans is not null)
        {
            _compiled.SetInput<int>(_spans, spans.ToArray());
            _run.Symbols[WellKnown.EntitySpanSymbol] = count;
        }

        _compiled.Run(_run);
        // Rows of [capacity] span logits or of [capacity, 3] word logits; the request's types come first.
        int per = TokenLevel ? 3 : 1;
        var padded = new float[count * _typeCapacity * per];
        _compiled.GetOutput<float>(WellKnown.LogitsOutput, padded);
        var logits = new float[count * types * per];
        for (int i = 0; i < count; i++)
        {
            padded.AsSpan(i * _typeCapacity * per, types * per).CopyTo(logits.AsSpan(i * types * per, types * per));
        }

        return logits;
    }

    /// <summary>A decoded span: first and last word, type, score.</summary>
    internal readonly record struct DecodedSpan(int Start, int End, int Type, float Score);

    /// <summary>
    /// GLiNER's span decoding of one window: candidates above the threshold in (start, width, type) order, sorted by descending score (stable),
    /// kept greedily unless they clash with a kept span (<c>has_overlapping</c> / <c>has_overlapping_nested</c>), returned by start.
    /// </summary>
    /// <param name="scores">Scores [spans, types], spans in (start, width) order with widths below <see cref="MaxEntityWords"/> and inside the window.</param>
    /// <param name="wordCount">Words of the window.</param>
    /// <param name="types">Entity types.</param>
    /// <param name="options">Threshold and overlap rules.</param>
    internal IReadOnlyList<DecodedSpan> Decode(float[] scores, int wordCount, int types, EntityExtractionOptions options)
        => Decode(scores, wordCount, MaxEntityWords, types, options);

    /// <inheritdoc cref="Decode(float[], int, int, EntityExtractionOptions)"/>
    internal static IReadOnlyList<DecodedSpan> Decode(float[] scores, int wordCount, int maxWidth, int types, EntityExtractionOptions options)
    {
        var candidates = new List<DecodedSpan>();
        int i = 0;
        for (int s = 0; s < wordCount; s++)
        {
            for (int width = 0; width < maxWidth && s + width < wordCount; width++, i++)
            {
                for (int c = 0; c < types; c++)
                {
                    if (scores[i * types + c] > options.Threshold)
                    {
                        candidates.Add(new DecodedSpan(s, s + width, c, scores[i * types + c]));
                    }
                }
            }
        }

        return Greedy(candidates, options);
    }

    /// <summary>
    /// GLiNER's <c>TokenDecoder</c> on one window of a token-level model: every word whose start score is above the threshold is paired with
    /// every later (or the same) word of the same type whose end score is above it (both in (word, type) order); the span is a candidate when no
    /// inside score of its words is below the threshold, scored by the smallest of its inside scores and the two boundary scores. Candidates are
    /// then kept greedily as in <see cref="Decode(float[], int, int, int, EntityExtractionOptions)"/>.
    /// </summary>
    /// <param name="scores">Sigmoid scores [words, types, 3] (start, end, inside).</param>
    /// <param name="wordCount">Words of the window.</param>
    /// <param name="types">Entity types.</param>
    /// <param name="options">Threshold and overlap rules.</param>
    internal static IReadOnlyList<DecodedSpan> DecodeTokens(float[] scores, int wordCount, int types, EntityExtractionOptions options)
    {
        float Score(int word, int type, int kind) => scores[(word * types + type) * 3 + kind];
        var starts = new List<(int Word, int Type)>();
        var ends = new List<(int Word, int Type)>();
        for (int w = 0; w < wordCount; w++)
        {
            for (int c = 0; c < types; c++)
            {
                if (Score(w, c, 0) > options.Threshold)
                {
                    starts.Add((w, c));
                }

                if (Score(w, c, 1) > options.Threshold)
                {
                    ends.Add((w, c));
                }
            }
        }

        var candidates = new List<DecodedSpan>();
        foreach (var (st, c) in starts)
        {
            foreach (var (ed, ce) in ends)
            {
                if (ed < st || ce != c)
                {
                    continue;
                }

                float score = MathF.Min(Score(st, c, 0), Score(ed, c, 1));
                bool inside = true;
                for (int w = st; w <= ed && inside; w++)
                {
                    float s = Score(w, c, 2);
                    inside = s >= options.Threshold;
                    score = MathF.Min(score, s);
                }

                if (inside)
                {
                    candidates.Add(new DecodedSpan(st, ed, c, score));
                }
            }
        }

        return Greedy(candidates, options);
    }

    // gliner's greedy_search: by descending score (stable), a candidate is kept unless it clashes with a kept span; the result by start.
    private static IReadOnlyList<DecodedSpan> Greedy(List<DecodedSpan> candidates, EntityExtractionOptions options)
    {
        var kept = new List<DecodedSpan>();
        foreach (var span in candidates.OrderByDescending(c => c.Score))
        {
            if (!kept.Any(k => Clash(span, k, options)))
            {
                kept.Add(span);
            }
        }

        return [.. kept.OrderBy(k => k.Start)];
    }

    private static bool Clash(DecodedSpan a, DecodedSpan b, EntityExtractionOptions options)
    {
        if (a.Start == b.Start && a.End == b.End)
        {
            return !options.MultiLabel;
        }

        bool disjoint = a.Start > b.End || b.Start > a.End;
        if (options.Flat)
        {
            return !disjoint;
        }

        bool nested = (a.Start <= b.Start && a.End >= b.End) || (b.Start <= a.Start && b.End >= a.End);
        return !(disjoint || nested);
    }

    /// <summary>
    /// GLiNER's whitespace word splitter, the regex <c>\w+(?:[-_]\w+)*|\S</c> on Python strings: a word is a run of letters, numbers and
    /// underscores (joined by single hyphens or underscores), any other non-space character is a word of its own. Offsets are UTF-16 indices;
    /// a surrogate pair stays one character.
    /// </summary>
    internal static List<(int Start, int End)> SplitWords(string text)
    {
        var words = new List<(int Start, int End)>();
        int i = 0;
        while (i < text.Length)
        {
            var rune = RuneAt(text, i);
            if (Rune.IsWhiteSpace(rune))
            {
                i += rune.Utf16SequenceLength;
                continue;
            }

            int start = i;
            if (!IsWordRune(rune))
            {
                i += rune.Utf16SequenceLength;
                words.Add((start, i));
                continue;
            }

            i = SkipWord(text, i);
            while (i + 1 < text.Length && text[i] is '-' or '_' && IsWordRune(RuneAt(text, i + 1)))
            {
                i = SkipWord(text, i + 1);
            }

            words.Add((start, i));
        }

        return words;
    }

    private static int SkipWord(string text, int i)
    {
        while (i < text.Length && RuneAt(text, i) is var r && IsWordRune(r))
        {
            i += r.Utf16SequenceLength;
        }

        return i;
    }

    // The character at i; a lone surrogate reads as U+FFFD of length 1 (Utf16SequenceLength of the replacement is 1 too).
    private static Rune RuneAt(string text, int i)
        => Rune.DecodeFromUtf16(text.AsSpan(i), out var rune, out _) == System.Buffers.OperationStatus.Done ? rune : Rune.ReplacementChar;

    // Python's \w on str: letters, numbers (decimal, letter-like and other numeric characters) and the underscore; no combining marks.
    private static bool IsWordRune(Rune r) => r.Value == '_' || Rune.IsLetter(r) || Rune.IsNumber(r);

    public void Dispose()
    {
        _compiled.Dispose();
        _gate.Dispose();
    }
}
