using System.Globalization;
using System.Text;
using Sharplight.Embeddings;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Classification;

/// <summary>
/// The built-in <see cref="IEntityExtractor"/> for GLiNER span models: builds GLiNER's prompt (<c>[CLS] &lt;&lt;ENT&gt;&gt; type1 … &lt;&lt;SEP&gt;&gt;
/// word1 … [SEP]</c>, every type and word tokenized on its own), runs the <see cref="WellKnown.ExtractEntitiesGraph"/> over the word windows of
/// all texts (several windows per pass, each a packed sequence) with the rows of the words' first tokens, of the types and every candidate span,
/// and decodes the sigmoid scores greedily (<c>gliner</c>'s
/// <c>SpanDecoder</c> with <c>greedy_search</c>). Token-level models (span mode "token_level") score every word as start / end / inside of each
/// type instead, and spans are assembled on the host (<c>TokenDecoder</c>, <see cref="DecodeTokens"/>).
/// <para>Bi-encoders (<see cref="WellKnown.EncodeEntityTypesGraph"/>): the sequence is <c>[CLS] word1 … [SEP]</c>; the types go through the label
/// encoder graph (its own tokenizer, <see cref="CanonicalKeys.GlinerLabelsPrefix"/>), packed up to the type capacity per run, and their embeddings are the extract graph's <see cref="WellKnown.EntityTypeEmbeddingsInput"/>. Embeddings of recently used types are
/// kept (<see cref="TypeCacheSize"/>), so repeated types are encoded once.</para>
/// </summary>
internal sealed class EntityExtractorClient : IEntityExtractor
{
    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly EncoderInputLayout _layout;
    private readonly CompiledModel _compiled;
    private readonly Value _tokens, _positions, _rowSpans, _seqSpans, _wordRows, _typeRows;
    private readonly Value? _types, _spans, _wordSpans, _groupSequences, _groupWords;
    private readonly bool _bi;
    private readonly int _typeWidth, _labelContext;
    private readonly ITokenizer? _labelTokenizer;
    private readonly EncoderInputLayout? _labelLayout;
    private readonly CompiledModel? _labels;
    private readonly Value? _labelTokens, _labelPositions, _labelRowSpans, _labelSeqSpans, _labelTypes;
    private readonly int _labelAxes;
    private readonly RunParameters _labelRun = new();
    private readonly Dictionary<string, float[]> _typeCache = new(StringComparer.Ordinal);
    private readonly Queue<string> _typeCacheOrder = new();

    /// <summary>Type embeddings kept by a bi-encoder extractor (the oldest are dropped first).</summary>
    internal const int TypeCacheSize = 4096;

    /// <summary>Most label encoder tokens per run (the label graph's row bound).</summary>
    private const int LabelTokensPerRun = 2048;
    private readonly int _axes, _embeddingRows, _entityToken, _separatorToken, _typeCapacity, _maxTokens, _maxGroups;

    /// <summary>Most word windows (sequences) per pass of the extraction graph.</summary>
    internal const int MaxSequencesPerPass = 64;

    private const int GroupRows = WellKnown.EntityGroupRows;

    /// <summary>Span (or word) groups of <see cref="GroupRows"/> rows one pass of the extraction graph holds (<see cref="HeadGroups"/>).</summary>
    internal int HeadGroupCount => _maxGroups;

    /// <summary>Words of a short window: the head is sized for <see cref="MaxSequencesPerPass"/> of them (#1859).</summary>
    internal const int ShortWindowWords = 64;

    /// <summary>
    /// Bound of the head's widest per-row activation (span representations [rows, 4D] f32; token-level scorer [words, C, 4D] f32) when it
    /// is sized beyond one full window for short windows (#1859).
    /// </summary>
    internal const long HeadBytes = 128L << 20;
    private readonly bool _embedEntityToken;
    private readonly bool _wordPrefixSpace;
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
        _wordPrefixSpace = md.TryGetValue(CanonicalKeys.GlinerWordPrefixSpace, out var wps) && Convert.ToBoolean(wps, CultureInfo.InvariantCulture);
        TokenLevel = md.TryGetValue(CanonicalKeys.GlinerSpanMode, out var sm) && sm is string mode && mode == "token_level";
        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        int maxWords = md.TryGetValue(CanonicalKeys.GlinerMaxWords, out var mw) ? Convert.ToInt32(mw, CultureInfo.InvariantCulture) : 384;
        MaxWords = Math.Max(1, Math.Min(maxWords, MaxSequenceLength - 4));
        // Token-level spans are bounded by the window only (TokenDecoder has no width limit).
        MaxEntityWords = TokenLevel ? MaxWords : Int(md, CanonicalKeys.GlinerMaxWidth);
        // Several windows per pass (#1015): a pass packs windows up to the head's rows (in groups of GroupRows), the batch tokens and
        // MaxSequencesPerPass. The head holds one full window, or (#1859) MaxSequencesPerPass short windows while that stays in HeadBytes.
        _maxGroups = HeadGroups(def, TokenLevel, MaxWords, MaxEntityWords);
        _maxTokens = Math.Max(MaxSequenceLength, model.Options.MaxBatchTokens);
        var symbols = new Dictionary<string, long>
        {
            [WellKnown.SequenceSymbol] = MaxSequencesPerPass,
            [WellKnown.EntityWordSymbol] = (long)_maxGroups * GroupRows,
            [WellKnown.EntityGroupSymbol] = _maxGroups,
        };

        _compiled = model.Compile(def.Graph(WellKnown.ExtractEntitiesGraph), symbols, _maxTokens, contextLength: 1);
        var g = _compiled.Graph;
        _tokens = g.Input(InputRole.TokenIds);
        _positions = g.Input(InputRole.Positions);
        _rowSpans = g.Input(InputRole.RowSpans);
        _seqSpans = g.Input(InputRole.SequenceSpans);
        _types = g.TryInput(InputRole.TokenTypes);
        _wordRows = Named(g, WellKnown.EntityWordRowsInput);
        _bi = def.Graphs.ContainsKey(WellKnown.EncodeEntityTypesGraph);
        _typeRows = Named(g, _bi ? WellKnown.EntityTypeEmbeddingsInput : WellKnown.EntityTypeRowsInput);
        _spans = TokenLevel ? null : Named(g, WellKnown.EntitySpansInput);
        _groupWords = TokenLevel ? Named(g, WellKnown.EntityGroupWordsInput) : null;
        _groupSequences = _bi ? null : Named(g, WellKnown.EntityGroupSequencesInput);
        _wordSpans = g.Inputs.FirstOrDefault(v => v.Name == WellKnown.EntityWordSpansInput);
        _axes = (int)_positions.Shape[-1].Fixed;
        _typeCapacity = Architectures.GlinerSpanHead.TypeCapacity;
        _embeddingRows = TokenEmbeddingRows.Of(g);
        if (_bi)
        {
            _typeWidth = (int)_typeRows.Shape[1].Fixed;
            var labelMetadata = md.Where(kv => kv.Key.StartsWith(CanonicalKeys.GlinerLabelsPrefix, StringComparison.Ordinal))
                .ToDictionary(kv => kv.Key[CanonicalKeys.GlinerLabelsPrefix.Length..], kv => kv.Value, StringComparer.Ordinal);
            _labelTokenizer = TokenizerFactory.Create(TokenizerData.FromMetadata(labelMetadata));
            _labelLayout = new EncoderInputLayout(labelMetadata, _labelTokenizer);
            _labelContext = Math.Min(LabelTokensPerRun, labelMetadata.TryGetValue("encoder.context_length", out var lc) ? Convert.ToInt32(lc, CultureInfo.InvariantCulture) : 512);
            _labels = model.Compile(def.Graph(WellKnown.EncodeEntityTypesGraph), new Dictionary<string, long> { [WellKnown.SequenceSymbol] = _typeCapacity },
                LabelTokensPerRun, contextLength: 1);
            var lg = _labels.Graph;
            _labelTokens = lg.Input(InputRole.TokenIds);
            _labelPositions = lg.Input(InputRole.Positions);
            _labelRowSpans = lg.Input(InputRole.RowSpans);
            _labelSeqSpans = lg.Input(InputRole.SequenceSpans);
            _labelTypes = lg.TryInput(InputRole.TokenTypes);
            _labelAxes = (int)_labelPositions.Shape[-1].Fixed;
        }

        Metadata = new TaskClientMetadata(ModelKinds.EntityExtraction, def.Name, def.Architecture);
    }

    /// <summary>
    /// Span (or word) groups of the extraction head: at least one full window of <paramref name="maxWords"/> words, and up to
    /// <see cref="MaxSequencesPerPass"/> windows of <see cref="ShortWindowWords"/> words while the head's widest activation stays within
    /// <see cref="HeadBytes"/> (#1859; one long window would otherwise bound a pass of short texts to a few windows).
    /// <c>SHARPLIGHT_GLINER_HEAD_GROUPS</c> sets the groups (a measurement override; at least one full window).
    /// </summary>
    internal static int HeadGroups(ModelDefinition def, bool tokenLevel, int maxWords, int maxEntityWords)
    {
        long full = tokenLevel ? maxWords : SpanCount(maxWords, maxEntityWords);
        int fullGroups = (int)((full + GroupRows - 1) / GroupRows);
        if (FeatureToggles.ReadInt("SHARPLIGHT_GLINER_HEAD_GROUPS") is { } forced && forced > 0)
        {
            return Math.Max(fullGroups, forced);
        }

        int shortWords = Math.Min(ShortWindowWords, maxWords);
        long shortGroups = (long)MaxSequencesPerPass * (((tokenLevel ? shortWords : SpanCount(shortWords, maxEntityWords)) + GroupRows - 1) / GroupRows);
        long rowBytes = HeadRowBytes(def, tokenLevel);
        long budgetGroups = rowBytes > 0 ? HeadBytes / rowBytes / GroupRows : 0;
        return (int)Math.Max(fullGroups, Math.Min(shortGroups, budgetGroups));
    }

    // Bytes per head row of the widest activation: span representations' MLP [rows, 4D] f32, the token-level scorer [words, C, 4D] f32
    // (0 when the weights are not there: the head stays at one full window).
    private static long HeadRowBytes(ModelDefinition def, bool tokenLevel)
    {
        string name = tokenLevel ? "gliner.scorer.in.pair.weight" : "gliner.span.out.in.weight";
        if (!def.Weights.TryGetValue(name, out var weight) || weight.Shape.Rank != 2)
        {
            return 0;
        }

        long width = Math.Max(weight.Shape[0].Fixed, weight.Shape[1].Fixed);
        return width * sizeof(float) * (tokenLevel ? Architectures.GlinerSpanHead.TypeCapacity : 1);
    }

    // The tokens of one pre-split word or entity type (gliner's is_split_into_words), with the space a ByteLevel add_prefix_space puts in front.
    private int[] EncodeWord(string word) => _tokenizer.Encode(_wordPrefixSpace ? " " + word : word, addSpecial: false, parseSpecial: false);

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

    public bool PrecomputesEntityTypes => _bi;

    public Task<PreparedEntityTypes> PrepareEntityTypesAsync(IReadOnlyList<string> entityTypes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(entityTypes);
        cancellationToken.ThrowIfCancellationRequested();
        Prompt(entityTypes);
        string[] names = [.. entityTypes];
        if (!_bi)
        {
            return Task.FromResult(new PreparedEntityTypes(names, this));
        }

        return BackgroundCompute.RunAsync(_gate, () => new PreparedEntityTypes(names, this, TypeEmbeddings(names), _typeWidth), cancellationToken);
    }

    public Task<IReadOnlyList<EntityExtractionResult>> ExtractAsync(IReadOnlyList<string> texts, PreparedEntityTypes entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(entityTypes);
        var embeddings = ReferenceEquals(entityTypes.Owner, this) && entityTypes.Width == _typeWidth ? entityTypes.Embeddings : null;
        return Extract(texts, entityTypes.Names, embeddings, options, cancellationToken);
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Extracts one entity type from one short text (#1468): the first runs of the graphs (and of the entity-type encoder of bi-encoder models) happen at load.</remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
        => ExtractAsync(["Paris is in France."], ["location"], null, cancellationToken);

    public Task<IReadOnlyList<EntityExtractionResult>> ExtractAsync(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default)
        => Extract(texts, entityTypes, null, options, cancellationToken);

    private Task<IReadOnlyList<EntityExtractionResult>> Extract(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes, float[]? embeddings,
        EntityExtractionOptions? options, CancellationToken cancellationToken)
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

        string[] names = [.. entityTypes];
        return BackgroundCompute.RunAsync<IReadOnlyList<EntityExtractionResult>>(_gate, () =>
        {
            var types = _bi ? embeddings ?? TypeEmbeddings(names) : null;
            return Extract(texts, names, prompt, types, options);
        }, cancellationToken);
    }

    /// <summary>
    /// The prompt tokens of the entity types and the row (counted after the leading special token) embedding each type; a bi-encoder has no
    /// prompt (the types are only checked).
    /// </summary>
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

            if (_bi)
            {
                continue;
            }

            rows[i] = tokens.Count + (_embedEntityToken ? 0 : 1);
            tokens.Add(_entityToken);
            tokens.AddRange(EncodeWord(entityTypes[i]));
        }

        if (_bi)
        {
            return ([], rows);
        }

        tokens.Add(_separatorToken);
        if (tokens.Count + 3 > MaxSequenceLength)
        {
            throw new ArgumentException($"The entity types take {tokens.Count} tokens; with the text at most {MaxSequenceLength} fit one pass.", nameof(entityTypes));
        }

        return ([.. tokens], rows);
    }

    /// <summary>One word window of a text read as one sequence of a pass.</summary>
    /// <param name="Text">Index of the text.</param>
    /// <param name="FirstWord">The window's first word in the text.</param>
    /// <param name="Words">Words of the window.</param>
    /// <param name="Sequence">The sequence's tokens and token types.</param>
    /// <param name="WordRows">The row of each word's first token in the sequence.</param>
    private sealed record Window(int Text, int FirstWord, int Words, PackedSequence Sequence, int[] WordRows)
    {
        /// <summary>Head rows of the window: its candidate spans, or its words for token-level models.</summary>
        public int Rows { get; init; }

        /// <summary>Span (or word) groups of the window.</summary>
        public int Groups => (Rows + GroupRows - 1) / GroupRows;
    }

    // Every text is cut into word windows; the windows of all texts are packed into passes, decoded and mapped back to their texts.
    private List<EntityExtractionResult> Extract(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes, (int[] Tokens, int[] TypeRows) prompt,
        float[]? types, EntityExtractionOptions options)
    {
        var words = new List<(int Start, int End)>[texts.Count];
        var windows = new List<Window>();
        var tokenCounts = new int[texts.Count];
        for (int t = 0; t < texts.Count; t++)
        {
            words[t] = SplitWords(texts[t]);
            foreach (var window in Windows(t, texts[t], words[t], prompt))
            {
                tokenCounts[t] += window.Sequence.Tokens.Length;
                if (window.Words > 0)
                {
                    windows.Add(window);
                }
            }
        }

        var entities = new List<TextEntity>[texts.Count];
        for (int t = 0; t < texts.Count; t++)
        {
            entities[t] = [];
        }

        foreach (var (window, scored) in RunPasses(windows, prompt, types))
        {
            for (int i = 0; i < scored.Length; i++)
            {
                scored[i] = 1f / (1f + MathF.Exp(-scored[i]));
            }

            var decoded = TokenLevel ? DecodeTokens(scored, window.Words, entityTypes.Count, options) : Decode(scored, window.Words, entityTypes.Count, options);
            string text = texts[window.Text];
            foreach (var span in decoded)
            {
                int start = words[window.Text][window.FirstWord + span.Start].Start;
                int end = words[window.Text][window.FirstWord + span.End].End;
                entities[window.Text].Add(new TextEntity(entityTypes[span.Type], span.Score, text[start..end], start, end));
            }
        }

        return [.. entities.Select((e, t) => new EntityExtractionResult(e, tokenCounts[t]))];
    }

    // The word windows of one text: from the first word on, the longest run of words that fits the word and token limits (at least one word;
    // a text without words gives one empty window).
    private IEnumerable<Window> Windows(int text, string value, List<(int Start, int End)> words, (int[] Tokens, int[] TypeRows) prompt)
    {
        var wordTokens = words.Select(w => EncodeWord(value.Substring(w.Start, w.End - w.Start))).ToList();
        int room = MaxSequenceLength - _layout.SingleSpecials - prompt.Tokens.Length;
        int first = 0;
        do
        {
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

            yield return MakeWindow(text, first, prompt, window);
            first = last;
        }
        while (first < words.Count);
    }

    private Window MakeWindow(int text, int firstWord, (int[] Tokens, int[] TypeRows) prompt, List<int[]> words)
    {
        var body = new List<int>(prompt.Tokens);
        var wordRows = new int[words.Count];
        for (int w = 0; w < words.Count; w++)
        {
            // A word without tokens (nothing left after normalization) reads the next row, where GLiNER reads a zero vector.
            wordRows[w] = 1 + body.Count;
            body.AddRange(words[w]);
        }

        var sequence = _layout.Single(body.ToArray());
        int n = sequence.Tokens.Length;
        for (int w = 0; w < words.Count; w++)
        {
            wordRows[w] = Math.Min(wordRows[w], n - 1);
        }

        int rows = TokenLevel ? words.Count : SpanCount(words.Count, MaxEntityWords);
        return new Window(text, firstWord, words.Count, sequence, wordRows) { Rows = rows };
    }

    // Candidate spans of a window of `words` words with widths below `maxWidth`.
    private static int SpanCount(int words, int maxWidth)
    {
        int count = 0;
        for (int s = 0; s < words; s++)
        {
            count += Math.Min(maxWidth, words - s);
        }

        return count;
    }

    /// <summary>
    /// The prompt tokens, word rows and span logits [spans, types] (spans in start, width order; token-level models: [words, types, 3], start /
    /// end / inside) of <paramref name="text"/> read as one window (the reference check of the tests).
    /// </summary>
    /// <exception cref="ArgumentException">The text does not fit one window.</exception>
    internal (int[] Tokens, int[] WordRows, float[] Logits) Logits(string text, IReadOnlyList<string> entityTypes)
    {
        var prompt = Prompt(entityTypes);
        var types = _bi ? TypeEmbeddings(entityTypes) : null;
        var words = SplitWords(text).Select(w => EncodeWord(text.Substring(w.Start, w.End - w.Start))).ToList();
        if (words.Count > MaxWords || prompt.Tokens.Length + words.Sum(w => w.Length) + _layout.SingleSpecials > MaxSequenceLength)
        {
            throw new ArgumentException("The text does not fit one window.", nameof(text));
        }

        var window = MakeWindow(0, 0, prompt, words);
        var logits = window.Words == 0 ? [] : RunPasses([window], prompt, types).Single().Logits;
        return (window.Sequence.Tokens, window.WordRows, logits);
    }

    /// <summary>The label encoder's tokens of an entity type (<c>[CLS] type [SEP]</c>, truncated to its context) of a bi-encoder.</summary>
    internal int[] LabelTokens(string entityType)
    {
        var tokens = _labelTokenizer!.Encode(entityType, addSpecial: false, parseSpecial: false);
        return _labelLayout!.Single(tokens.AsSpan(0, Math.Min(tokens.Length, _labelContext - _labelLayout.SingleSpecials))).Tokens;
    }

    /// <summary>
    /// The type representations [types, D] of a bi-encoder (label encoder, mean, projection, prompt MLP): from the cache, the others encoded
    /// in packed runs of up to the type capacity and <see cref="LabelTokensPerRun"/> tokens.
    /// </summary>
    internal float[] TypeEmbeddings(IReadOnlyList<string> entityTypes)
    {
        var missing = entityTypes.Distinct(StringComparer.Ordinal).Where(t => !_typeCache.ContainsKey(t)).ToList();
        var fresh = new Dictionary<string, float[]>(StringComparer.Ordinal);
        for (int first = 0; first < missing.Count;)
        {
            var batch = new List<(string Name, int[] Tokens)>();
            int rows = 0;
            while (first < missing.Count && batch.Count < _typeCapacity)
            {
                var tokens = LabelTokens(missing[first]);
                if (batch.Count > 0 && rows + tokens.Length > LabelTokensPerRun)
                {
                    break;
                }

                batch.Add((missing[first], tokens));
                rows += tokens.Length;
                first++;
            }

            var output = EncodeLabels(batch.Select(b => b.Tokens).ToList(), rows);
            for (int i = 0; i < batch.Count; i++)
            {
                fresh[batch[i].Name] = output.AsSpan(i * _typeWidth, _typeWidth).ToArray();
            }
        }

        var result = new float[entityTypes.Count * _typeWidth];
        for (int i = 0; i < entityTypes.Count; i++)
        {
            (fresh.TryGetValue(entityTypes[i], out var e) ? e : _typeCache[entityTypes[i]]).CopyTo(result.AsSpan(i * _typeWidth));
        }

        foreach (var (name, embedding) in fresh)
        {
            _typeCache[name] = embedding;
            _typeCacheOrder.Enqueue(name);
            while (_typeCache.Count > TypeCacheSize)
            {
                _typeCache.Remove(_typeCacheOrder.Dequeue());
            }
        }

        return result;
    }

    /// <summary>Drops the kept type embeddings.</summary>
    internal void ClearTypeCache()
    {
        _typeCache.Clear();
        _typeCacheOrder.Clear();
    }

    // One packed run of the label encoder graph: [sequences, D].
    private float[] EncodeLabels(List<int[]> sequences, int rows)
    {
        var tokens = new int[rows];
        var positions = new int[rows * _labelAxes];
        var spans = new int[rows * 2];
        var seqSpans = new int[sequences.Count * 2];
        int r = 0;
        for (int s = 0; s < sequences.Count; s++)
        {
            var seq = sequences[s];
            seqSpans[s * 2] = r;
            seqSpans[s * 2 + 1] = seq.Length;
            for (int t = 0; t < seq.Length; t++)
            {
                tokens[r + t] = seq[t];
                positions.AsSpan((r + t) * _labelAxes, Math.Min(_labelAxes, 3)).Fill(t);
                spans[(r + t) * 2] = r;
                spans[(r + t) * 2 + 1] = seq.Length;
            }

            r += seq.Length;
        }

        var labels = _labels!;
        labels.SetInput<int>(_labelTokens!, tokens);
        labels.SetInput<int>(_labelPositions!, positions);
        if (_labelTypes is not null)
        {
            labels.SetInput<int>(_labelTypes, new int[rows]);
        }

        labels.SetInput<int>(_labelRowSpans!, spans);
        labels.SetInput<int>(_labelSeqSpans!, seqSpans);
        _labelRun.Symbols[WellKnown.TokenSymbol] = rows;
        _labelRun.Symbols[WellKnown.SequenceSymbol] = sequences.Count;
        labels.Run(_labelRun);
        var output = new float[sequences.Count * _typeWidth];
        labels.GetOutput<float>(WellKnown.EmbeddingsOutput, output);
        return output;
    }

    /// <summary>
    /// Runs <paramref name="windows"/> in as few passes as fit: per window the logit of every candidate span (in start, width order) for every
    /// type; token-level models: the start, end and inside logits of every word and type ([words, types, 3]).
    /// </summary>
    private IEnumerable<(Window Window, float[] Logits)> RunPasses(List<Window> windows, (int[] Tokens, int[] TypeRows) prompt, float[]? typeEmbeddings)
    {
        for (int first = 0; first < windows.Count;)
        {
            int last = first;
            int tokens = 0;
            int groups = 0;
            while (last < windows.Count && last - first < MaxSequencesPerPass && (last == first
                || (tokens + windows[last].Sequence.Tokens.Length <= _maxTokens && groups + windows[last].Groups <= _maxGroups)))
            {
                tokens += windows[last].Sequence.Tokens.Length;
                groups += windows[last].Groups;
                last++;
            }

            var pass = windows.GetRange(first, last - first);
            var logits = Run(pass, prompt, typeEmbeddings, tokens, groups);
            for (int i = 0; i < pass.Count; i++)
            {
                yield return (pass[i], logits[i]);
            }

            first = last;
        }
    }

    // One pass over the packed windows (tokens and groups: their totals): the logits of each window.
    private float[][] Run(List<Window> pass, (int[] Tokens, int[] TypeRows) prompt, float[]? typeEmbeddings, int n, int groups)
    {
        var tokens = new int[n];
        var tokenTypes = _types is null ? null : new int[n];
        var positions = new int[n * _axes];
        var rows = new int[n * 2];
        var seqSpans = new int[pass.Count * 2];
        var wordRows = new int[pass.Sum(w => w.Words)];
        var wordSpans = new int[pass.Count * 2];
        var typeRows = new int[pass.Count * _typeCapacity];
        var groupSequences = new int[groups];
        var groupRows = new int[groups * GroupRows * (TokenLevel ? 1 : 2)];
        int row = 0, word = 0, group = 0;
        for (int s = 0; s < pass.Count; s++)
        {
            var window = pass[s];
            var sequence = window.Sequence;
            int length = sequence.Tokens.Length;
            TokenEmbeddingRows.Check(sequence.Tokens, _embeddingRows, "texts");
            sequence.Tokens.CopyTo(tokens, row);
            if (tokenTypes is not null)
            {
                sequence.TokenTypes?.CopyTo(tokenTypes, row);
            }

            for (int t = 0; t < length; t++)
            {
                positions.AsSpan((row + t) * _axes, Math.Min(_axes, 3)).Fill(t);
                rows[(row + t) * 2] = row;
                rows[(row + t) * 2 + 1] = length;
            }

            seqSpans[s * 2] = row;
            seqSpans[s * 2 + 1] = length;
            wordSpans[s * 2] = word;
            wordSpans[s * 2 + 1] = window.Words;
            for (int w = 0; w < window.Words; w++)
            {
                wordRows[word + w] = row + window.WordRows[w];
            }

            // Unused type entries read the sequence's first row (their columns are ignored).
            typeRows.AsSpan(s * _typeCapacity, _typeCapacity).Fill(row);
            for (int t = 0; t < prompt.TypeRows.Length && !_bi; t++)
            {
                typeRows[s * _typeCapacity + t] = row + prompt.TypeRows[t] + 1;
            }

            // The window's head rows (spans, or words) in groups of GroupRows; unused rows of its last group repeat its first.
            int r = group * GroupRows;
            if (TokenLevel)
            {
                for (int i = 0; i < window.Groups * GroupRows; i++)
                {
                    groupRows[r + i] = word + (i < window.Words ? i : 0);
                }
            }
            else
            {
                int i = 0;
                for (int st = 0; st < window.Words; st++)
                {
                    for (int width = 0; width < MaxEntityWords && st + width < window.Words; width++, i++)
                    {
                        groupRows[(r + i) * 2] = word + st;
                        groupRows[(r + i) * 2 + 1] = word + st + width;
                    }
                }

                for (; i < window.Groups * GroupRows; i++)
                {
                    groupRows[(r + i) * 2] = word;
                    groupRows[(r + i) * 2 + 1] = word;
                }
            }

            groupSequences.AsSpan(group, window.Groups).Fill(s);
            row += length;
            word += window.Words;
            group += window.Groups;
        }

        _compiled.SetInput<int>(_tokens, tokens);
        _compiled.SetInput<int>(_positions, positions);
        if (_types is not null)
        {
            _compiled.SetInput<int>(_types, tokenTypes!);
        }

        _compiled.SetInput<int>(_rowSpans, rows);
        _compiled.SetInput<int>(_seqSpans, seqSpans);
        _compiled.SetInput<int>(_wordRows, wordRows);
        if (_wordSpans is not null)
        {
            _compiled.SetInput<int>(_wordSpans, wordSpans);
        }

        if (typeEmbeddings is not null)
        {
            var embeddings = new float[_typeCapacity * _typeWidth];
            typeEmbeddings.CopyTo(embeddings, 0);
            _compiled.SetInput<float>(_typeRows, embeddings);
        }
        else
        {
            _compiled.SetInput<int>(_typeRows, typeRows);
        }

        if (_groupSequences is not null)
        {
            _compiled.SetInput<int>(_groupSequences, groupSequences);
        }

        _compiled.SetInput<int>(TokenLevel ? _groupWords! : _spans!, groupRows);
        _run.Symbols[WellKnown.TokenSymbol] = n;
        _run.Symbols[WellKnown.SequenceSymbol] = pass.Count;
        _run.Symbols[WellKnown.EntityWordSymbol] = word;
        _run.Symbols[WellKnown.EntityGroupSymbol] = groups;
        _compiled.Run(_run);
        // Rows of [capacity] span logits or of [capacity, 3] word logits; the request's types come first.
        int per = TokenLevel ? 3 : 1;
        int types = prompt.TypeRows.Length;
        var padded = new float[groups * GroupRows * _typeCapacity * per];
        _compiled.GetOutput<float>(WellKnown.LogitsOutput, padded);
        var result = new float[pass.Count][];
        group = 0;
        for (int s = 0; s < pass.Count; s++)
        {
            var window = pass[s];
            var logits = new float[window.Rows * types * per];
            for (int i = 0; i < window.Rows; i++)
            {
                padded.AsSpan((group * GroupRows + i) * _typeCapacity * per, types * per).CopyTo(logits.AsSpan(i * types * per, types * per));
            }

            result[s] = logits;
            group += window.Groups;
        }

        return result;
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
        _labels?.Dispose();
        _gate.Dispose();
    }
}
