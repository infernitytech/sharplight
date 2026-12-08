using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Bio;

/// <summary>
/// The <see cref="IBioSequenceModel"/> of causal DNA language models (Evo 1; <see cref="CanonicalKeys.BioSequenceAlphabet"/> on a model with a
/// <see cref="WellKnown.DecodeGraph"/> and no masked-LM head): runs the language-model graph over one sequence at a time from reset states, in
/// chunks of up to <see cref="TaskLoadOptions.MaxBatchTokens"/> rows that continue the states of the previous chunk (the recurrent states of the
/// convolutions and scans, the attention KV caches), and reads log-likelihoods, log-likelihood ratios and embeddings from the logits of every row and
/// the final hidden states on the host (#1866). Sequences are limited to the compiled context: <see cref="TaskLoadOptions.ContextLength"/> when it
/// is longer than one pass, else one pass (<see cref="TaskLoadOptions.MaxBatchTokens"/>), at most the model's context — the attention KV
/// caches grow with it (Evo 1 131k: about 6.4 GB at f16 for the full 131,072 tokens), so long contexts are opt-in.
/// </summary>
internal sealed class CausalBioSequenceModelClient : IBioSequenceModel
{
    private const string NucleotideWarmUp = "ACGTTAGCCATGGACTTAGC";
    private const string RowsSymbol = "R";

    private readonly TaskModel _model;
    private readonly CompiledModel _compiled;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly Value _tokens, _positions, _rows;
    private readonly RunParameters _run = new();
    private readonly string[] _vocabulary;
    private readonly int _hidden;
    private readonly int _chunk;

    /// <summary>
    /// Compiles the language-model graph of <paramref name="model"/> for chunks of up to <see cref="TaskLoadOptions.MaxBatchTokens"/> rows and a context of
    /// <see cref="TaskLoadOptions.ContextLength"/> tokens (at least one chunk), at most the model's context.
    /// </summary>
    public CausalBioSequenceModelClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        _tokenizer = model.CreateTokenizer();
        _hidden = def.Property(WellKnown.EmbeddingLength, 0);
        int vocabulary = def.Property(WellKnown.VocabSize, 0);
        if (_hidden <= 0 || vocabulary <= 0)
        {
            throw new InvalidDataException($"Model '{def.Name}' declares no hidden size or vocabulary size.");
        }

        int context = def.Property(WellKnown.ContextLength, 0);
        int rows = model.Options.MaxBatchTokens;
        if (rows <= 0)
        {
            throw new ArgumentException($"Model '{def.Name}' needs a positive {nameof(TaskLoadOptions.MaxBatchTokens)} (rows per pass).", nameof(model));
        }

        // ContextLength only extends the limit beyond one pass: hosting sets it on every task model (4096 by default), which must not cut
        // the one-pass limit of a model loaded with more rows.
        int requested = Math.Max(model.Options.ContextLength, rows);
        MaxSequenceLength = context > 0 ? Math.Min(context, requested) : requested;
        _chunk = Math.Min(rows, MaxSequenceLength);
        var graph = def.Graph(WellKnown.DecodeGraph);
        _compiled = model.Compile(graph, new Dictionary<string, long> { [RowsSymbol] = _chunk }, _chunk, contextLength: MaxSequenceLength);
        var g = _compiled.Graph;
        _tokens = g.Input(InputRole.TokenIds);
        _positions = g.Input(InputRole.Positions);
        _rows = g.Input(InputRole.OutputRows);
        _vocabulary = [.. Enumerable.Range(0, vocabulary).Select(i => _tokenizer.TokenString(i) ?? $"<{i}>")];
        Alphabet = def.SourceMetadata.TryGetValue(CanonicalKeys.BioSequenceAlphabet, out var alphabet) && alphabet is string a ? a : "dna";
        Metadata = new TaskClientMetadata(ModelKinds.BioSequence, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public string Alphabet { get; }

    public IReadOnlyList<string> Vocabulary => _vocabulary;

    public string MaskToken => "";

    public int EmbeddingLength => _hidden;

    public int MaxSequenceLength { get; }

    public bool PredictsContacts => false;

    public bool IsCausal => true;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Scores one short sequence: the first run of the graph happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
        => await ScoreSequencesAsync([Alphabet == "rna" ? NucleotideWarmUp.Replace('T', 'U') : NucleotideWarmUp], cancellationToken).ConfigureAwait(false);

    public Task<BioSequenceEmbeddingResult> EmbedAsync(IReadOnlyList<string> sequences, BioSequenceEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        cancellationToken.ThrowIfCancellationRequested();
        var encoded = sequences.Select(s => Encode(s ?? throw new ArgumentNullException(nameof(sequences)))).ToList();
        bool residues = options?.IncludeResidues ?? false;
        return BackgroundCompute.RunAsync(_gate, () => Embed(encoded, residues), cancellationToken);
    }

    public Task<BioSequencePrediction> PredictAsync(string sequence, CancellationToken cancellationToken = default)
        => throw new NotSupportedException($"Model '{_model.Definition.Name}' is a causal language model; it has no masked-LM predictions (score sequences or variants instead).");

    public Task<BioContactMap> PredictContactsAsync(string sequence, CancellationToken cancellationToken = default)
        => throw new NotSupportedException($"Model '{_model.Definition.Name}' has no contact-prediction head.");

    public Task<IReadOnlyList<BioSequenceLikelihood>> ScoreSequencesAsync(IReadOnlyList<string> sequences, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        cancellationToken.ThrowIfCancellationRequested();
        var encoded = sequences.Select(s => Encode(s ?? throw new ArgumentNullException(nameof(sequences)))).ToList();
        return BackgroundCompute.RunAsync<IReadOnlyList<BioSequenceLikelihood>>(_gate, () => [.. encoded.Select(Likelihood)], cancellationToken);
    }

    public Task<IReadOnlyList<BioVariantScore>> ScoreVariantsAsync(string sequence, IReadOnlyList<string> variants, BioVariantScoringOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        ArgumentNullException.ThrowIfNull(variants);
        cancellationToken.ThrowIfCancellationRequested();
        if ((options?.Method ?? BioVariantScoring.LogLikelihoodRatio) != BioVariantScoring.LogLikelihoodRatio)
        {
            throw new NotSupportedException($"Model '{_model.Definition.Name}' is a causal language model: its variant scores are log-likelihood ratios ({nameof(BioVariantScoring.LogLikelihoodRatio)}).");
        }

        var wildType = Encode(sequence);
        var residues = BioResidues.Letters(_tokenizer, wildType.Tokens.AsSpan(wildType.First, wildType.Count));
        var mutants = new List<(string Text, int[] Tokens)>(variants.Count);
        foreach (var v in variants)
        {
            var tokens = (int[])wildType.Tokens.Clone();
            foreach (var s in BioResidues.Resolve(_tokenizer, _vocabulary.Length, BioVariants.Parse(v), residues, v))
            {
                tokens[wildType.First + s.Position] = s.Mutant;
            }

            mutants.Add((v, tokens));
        }

        return BackgroundCompute.RunAsync<IReadOnlyList<BioVariantScore>>(_gate, () =>
        {
            double reference = Likelihood(wildType).LogLikelihood;
            return [.. mutants.Select(m => new BioVariantScore(m.Text, Likelihood(wildType with { Tokens = m.Tokens }).LogLikelihood - reference))];
        }, cancellationToken);
    }

    // The tokens of a sequence (Evo's byte tokenizer adds none in front or at the end) and the span of its residue tokens.
    private Encoded Encode(string sequence)
    {
        var tokens = _tokenizer.Encode(sequence, addSpecial: true, parseSpecial: false);
        if (tokens.Length > MaxSequenceLength)
        {
            throw new ArgumentException($"The sequence has {tokens.Length} tokens; the model was loaded for at most {MaxSequenceLength} "
                + $"(raise {nameof(TaskLoadOptions.ContextLength)}, up to the model's context).", nameof(sequence));
        }

        if (tokens.Length == 0)
        {
            throw new ArgumentException("The sequence is empty.", nameof(sequence));
        }

        int first = _tokenizer.AddBos ? 1 : 0;
        int count = tokens.Length - first - (_tokenizer.AddEos ? 1 : 0);
        return new Encoded(tokens, first, Math.Max(0, count));
    }

    // The sequence from reset states in chunks of up to _chunk rows, each continuing the states of the ones before (positions and n_past = the rows
    // done): per chunk, its first row, its row count and the logits (rows · vocabulary) or hidden states (rows · hidden) of its rows.
    private void Forward(int[] tokens, bool wantLogits, bool wantHidden, ChunkAction onChunk)
    {
        int v = _vocabulary.Length;
        using var logits = wantLogits ? _model.BufferPool.Rent<float>(_chunk * v) : null;
        using var hidden = wantHidden ? _model.BufferPool.Rent<float>(_chunk * _hidden) : null;
        var chunkTokens = new int[_chunk];
        var positions = new int[_chunk];
        var rows = new int[_chunk];
        _run.SkipOutputs.Clear();
        if (!wantLogits)
        {
            _run.SkipOutputs.Add("logits");
        }

        _compiled.ResetState();
        for (int start = 0; start < tokens.Length; start += _chunk)
        {
            int n = Math.Min(_chunk, tokens.Length - start);
            tokens.AsSpan(start, n).CopyTo(chunkTokens);
            for (int t = 0; t < n; t++)
            {
                positions[t] = start + t;
                rows[t] = t;
            }

            _compiled.SetInput<int>(_tokens, chunkTokens.AsSpan(0, n));
            _compiled.SetInput<int>(_positions, positions.AsSpan(0, n));
            _compiled.SetInput<int>(_rows, rows.AsSpan(0, n));
            _run.Symbols[WellKnown.TokenSymbol] = n;
            _run.Symbols[RowsSymbol] = n;
            _run.Scalars[WellKnown.PastScalar] = start;
            _compiled.Run(_run);
            Span<float> l = logits is null ? [] : logits.Span[..(n * v)];
            Span<float> h = hidden is null ? [] : hidden.Span[..(n * _hidden)];
            if (!l.IsEmpty)
            {
                _compiled.GetOutput<float>("logits", l);
            }

            if (!h.IsEmpty)
            {
                _compiled.GetOutput<float>("hidden", h);
            }

            onChunk(start, n, l, h);
        }
    }

    // The sum of every next-token log-probability: row t of the logits predicts token t + 1, so the last row of a chunk predicts the next chunk's first token.
    private BioSequenceLikelihood Likelihood(Encoded e)
    {
        int n = e.Tokens.Length;
        int v = _vocabulary.Length;
        double sum = 0;
        Forward(e.Tokens, wantLogits: true, wantHidden: false, (start, rows, logits, _) =>
        {
            for (int r = 0; r < rows && start + r + 1 < n; r++)
            {
                var row = logits.Slice(r * v, v);
                sum += row[e.Tokens[start + r + 1]] - BioResidues.LogSumExp(row);
            }
        });
        return new BioSequenceLikelihood(sum, n - 1);
    }

    private BioSequenceEmbeddingResult Embed(List<Encoded> encoded, bool includeResidues)
    {
        var embeddings = new List<BioSequenceEmbedding>(encoded.Count);
        try
        {
            foreach (var e in encoded)
            {
                var buffer = _model.BufferPool.Rent<float>(_hidden * (includeResidues ? 1 + e.Count : 1));
                try
                {
                    var mean = new double[_hidden];
                    Forward(e.Tokens, wantLogits: false, wantHidden: true, (start, rows, _, hidden) =>
                    {
                        // The residue rows of this chunk (the tokens after any start token and before any end token).
                        int from = Math.Max(start, e.First);
                        int to = Math.Min(start + rows, e.First + e.Count);
                        for (int t = from; t < to; t++)
                        {
                            var row = hidden.Slice((t - start) * _hidden, _hidden);
                            for (int c = 0; c < _hidden; c++)
                            {
                                mean[c] += row[c];
                            }

                            if (includeResidues)
                            {
                                row.CopyTo(buffer.Span[((1 + t - e.First) * _hidden)..]);
                            }
                        }
                    });
                    for (int c = 0; c < _hidden; c++)
                    {
                        buffer.Span[c] = e.Count == 0 ? 0f : (float)(mean[c] / e.Count);
                    }
                }
                catch
                {
                    buffer.Dispose();
                    throw;
                }

                embeddings.Add(new BioSequenceEmbedding(buffer, _hidden, e.Tokens.AsSpan(e.First, e.Count).ToArray()));
            }
        }
        catch
        {
            foreach (var embedding in embeddings)
            {
                embedding.Dispose();
            }

            throw;
        }

        return new BioSequenceEmbeddingResult(embeddings);
    }

    public void Dispose()
    {
        _compiled.Dispose();
        _gate.Dispose();
    }

    private readonly record struct Encoded(int[] Tokens, int First, int Count);

    private delegate void ChunkAction(int start, int rows, Span<float> logits, Span<float> hidden);
}
