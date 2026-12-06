using System.Globalization;
using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Bio;

/// <summary>
/// The built-in <see cref="IBioSequenceModel"/>: runs the <see cref="WellKnown.PredictMaskedGraph"/> (per token the masked-LM logits followed by the
/// final hidden state) on packed sequences and reads embeddings, log-probabilities and variant scores from its rows on the host.
/// </summary>
internal sealed class BioSequenceModelClient : IBioSequenceModel
{
    private const string ProteinWarmUp = "MKTAYIAKQR";
    private const string NucleotideWarmUp = "ACGTTAGCCATGGACTTAGC";

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly ITokenizer _tokenizer;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly string[] _vocabulary;
    private readonly int _hidden;
    private readonly int _logitRows;   // the head's vocabulary rows; ESM C pads them past the tokenizer's vocabulary (64 for 33 tokens)
    private readonly int _maskId;
    private readonly int _kmer;
    private PackedBatchRunner? _contacts;   // compiled at the first contact prediction
    private float[]? _contactWeights;

    /// <summary>Compiles the masked-LM graph of <paramref name="model"/> onto its devices.</summary>
    /// <exception cref="NotSupportedException">The model has no <see cref="WellKnown.PredictMaskedGraph"/> or no mask token.</exception>
    public BioSequenceModelClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.PredictMaskedGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.PredictMaskedGraph}' graph (not a biological sequence model with a masked-LM head).");
        }

        _tokenizer = model.CreateTokenizer();
        _maskId = def.SourceMetadata.TryGetValue(CanonicalKeys.TokenizerMaskId, out var mask) ? Convert.ToInt32(mask, CultureInfo.InvariantCulture)
            : throw new NotSupportedException($"Model '{def.Name}' has no mask token ({CanonicalKeys.TokenizerMaskId}).");
        _runner = TextEmbedderClient.Compile(model, WellKnown.PredictMaskedGraph, WellKnown.TokenFeaturesOutput);
        try
        {
            _hidden = def.Property(WellKnown.EmbeddingLength, 0);
            _logitRows = _runner.OutputWidth - _hidden;
            if (_hidden <= 0 || _logitRows <= 0)
            {
                throw new InvalidDataException($"Model '{def.Name}': '{WellKnown.TokenFeaturesOutput}' has {_runner.OutputWidth} columns for a hidden size of {_hidden}.");
            }

            int vocabularyRows = Math.Min(_logitRows, _tokenizer.VocabSize);
            _vocabulary = [.. Enumerable.Range(0, vocabularyRows).Select(i => _tokenizer.TokenString(i) ?? $"<{i}>")];
        }
        catch
        {
            _runner.Dispose();
            throw;
        }

        MaskToken = _tokenizer.TokenString(_maskId) ?? "<mask>";
        Alphabet = def.SourceMetadata.TryGetValue(CanonicalKeys.BioSequenceAlphabet, out var alphabet) && alphabet is string a ? a : "protein";
        _kmer = def.SourceMetadata.TryGetValue(CanonicalKeys.BioSequenceKmer, out var kmer) ? Convert.ToInt32(kmer, CultureInfo.InvariantCulture) : 0;
        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens);
        PredictsContacts = def.Graphs.ContainsKey(WellKnown.PredictContactsGraph);
        Metadata = new TaskClientMetadata(ModelKinds.BioSequence, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public string Alphabet { get; }

    public IReadOnlyList<string> Vocabulary => _vocabulary;

    public string MaskToken { get; }

    public int EmbeddingLength => _hidden;

    public int MaxSequenceLength { get; }

    public bool PredictsContacts { get; }

    private int Width => _logitRows + _hidden;

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : serviceKey is null && serviceType.IsInstanceOfType(_tokenizer) ? _tokenizer : null;

    /// <inheritdoc/>
    /// <remarks>Predicts one short sequence: the first run of the graph happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        string warmUp = Alphabet == "protein" ? ProteinWarmUp : Alphabet == "rna" ? NucleotideWarmUp.Replace('T', 'U') : NucleotideWarmUp;
        using var prediction = await PredictAsync(warmUp, cancellationToken).ConfigureAwait(false);
    }

    public Task<BioSequenceEmbeddingResult> EmbedAsync(IReadOnlyList<string> sequences, BioSequenceEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        cancellationToken.ThrowIfCancellationRequested();
        var encoded = sequences.Select(s => Encode(s ?? throw new ArgumentNullException(nameof(sequences)))).ToList();
        bool residues = options?.IncludeResidues ?? false;
        return BackgroundCompute.RunAsync(_gate, () => Embed(encoded, residues), cancellationToken);
    }

    public Task<BioSequencePrediction> PredictAsync(string sequence, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        cancellationToken.ThrowIfCancellationRequested();
        var encoded = Encode(sequence);
        return BackgroundCompute.RunAsync(_gate, () => Predict(encoded), cancellationToken);
    }

    public Task<IReadOnlyList<BioVariantScore>> ScoreVariantsAsync(string sequence, IReadOnlyList<string> variants, BioVariantScoringOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        ArgumentNullException.ThrowIfNull(variants);
        cancellationToken.ThrowIfCancellationRequested();
        var encoded = Encode(sequence);
        var residues = ResidueLetters(encoded);
        var parsed = variants.Select(v => (Text: v, Substitutions: Resolve(BioVariants.Parse(v), residues, v))).ToList();
        var method = options?.Method ?? BioVariantScoring.MaskedMarginal;
        return BackgroundCompute.RunAsync<IReadOnlyList<BioVariantScore>>(_gate, () => Score(encoded, parsed, method), cancellationToken);
    }

    public Task<BioContactMap> PredictContactsAsync(string sequence, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        cancellationToken.ThrowIfCancellationRequested();
        if (!PredictsContacts)
        {
            throw new NotSupportedException($"Model '{_model.Definition.Name}' has no contact-prediction head ('{WellKnown.PredictContactsGraph}' graph).");
        }

        var encoded = Encode(sequence);
        return BackgroundCompute.RunAsync(_gate, () => PredictContacts(encoded), cancellationToken);
    }

    // The tokens of a sequence with its special tokens, and the span of its residue tokens.
    private Encoded Encode(string sequence)
    {
        var tokens = _tokenizer.Encode(Kmers(sequence), addSpecial: true, parseSpecial: true);
        if (tokens.Length > MaxSequenceLength)
        {
            throw new ArgumentException($"The sequence has {tokens.Length} tokens (special tokens included); the model accepts at most {MaxSequenceLength}.", nameof(sequence));
        }

        if (tokens.Length == 0)
        {
            throw new ArgumentException("The sequence is empty and the tokenizer adds no special tokens.", nameof(sequence));
        }

        int first = _tokenizer.AddBos ? 1 : 0;
        int count = tokens.Length - first - (_tokenizer.AddEos ? 1 : 0);
        return new Encoded(tokens, first, Math.Max(0, count));
    }

    // Models over overlapping k-mers (DNABERT) read "ACGTAC CGTACG GTACGT ...": a sequence of plain letters is written that way; text with
    // whitespace (already k-mers, e.g. with mask tokens in place of k-mers) is tokenized as it is.
    private string Kmers(string sequence)
    {
        if (_kmer <= 1 || sequence.Length < _kmer || sequence.AsSpan().ContainsAny(" \t\r\n") || sequence.Contains(MaskToken, StringComparison.Ordinal))
        {
            return sequence;
        }

        var text = new System.Text.StringBuilder((sequence.Length - _kmer + 1) * (_kmer + 1));
        for (int i = 0; i + _kmer <= sequence.Length; i++)
        {
            if (i > 0)
            {
                text.Append(' ');
            }

            text.Append(sequence, i, _kmer);
        }

        return text.ToString();
    }

    private PooledBuffer<float> Run(IReadOnlyList<int[]> sequences) => _runner.Run([.. sequences.Select(t => new PackedSequence(t))], _model.BufferPool);

    private BioSequenceEmbeddingResult Embed(List<Encoded> encoded, bool includeResidues)
    {
        var embeddings = new List<BioSequenceEmbedding>(encoded.Count);
        try
        {
            using var rows = Run([.. encoded.Select(e => e.Tokens)]);
            int offset = 0;
            var mean = new double[_hidden];
            foreach (var e in encoded)
            {
                var block = rows.Span.Slice(offset, e.Tokens.Length * Width);
                offset += block.Length;
                var buffer = _model.BufferPool.Rent<float>(_hidden * (includeResidues ? 1 + e.Count : 1));
                Array.Clear(mean);
                for (int r = 0; r < e.Count; r++)
                {
                    var hidden = block.Slice((e.First + r) * Width + _logitRows, _hidden);
                    for (int h = 0; h < _hidden; h++)
                    {
                        mean[h] += hidden[h];
                    }

                    if (includeResidues)
                    {
                        hidden.CopyTo(buffer.Span[((1 + r) * _hidden)..]);
                    }
                }

                for (int h = 0; h < _hidden; h++)
                {
                    buffer.Span[h] = e.Count == 0 ? 0f : (float)(mean[h] / e.Count);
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

    private BioSequencePrediction Predict(Encoded e)
    {
        using var rows = Run([e.Tokens]);
        int v = _vocabulary.Length;
        var buffer = _model.BufferPool.Rent<float>(e.Count * v);
        try
        {
            for (int r = 0; r < e.Count; r++)
            {
                LogSoftmax(rows.Span.Slice((e.First + r) * Width, _logitRows), buffer.Span.Slice(r * v, v));
            }

            return new BioSequencePrediction(buffer, _vocabulary, e.Tokens.AsSpan(e.First, e.Count).ToArray(), _kmer);
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    private BioContactMap PredictContacts(Encoded e)
    {
        // The queries and keys of every attention layer, one row per token; the maps and the regression run on the host (BioContactHead).
        _contacts ??= TextEmbedderClient.Compile(_model, WellKnown.PredictContactsGraph, WellKnown.AttentionQueriesKeysOutput, MaxSequenceLength);
        var def = _model.Definition;
        _contactWeights ??= WeightValues.ReadFloats(def.Weights[Architectures.ContactPredictionHead.RegressionWeight]);
        float bias = def.Weights.TryGetValue(Architectures.ContactPredictionHead.RegressionBias, out var b) ? WeightValues.ReadFloats(b)[0] : 0f;
        using var rows = _contacts.Run([new PackedSequence(e.Tokens)], _model.BufferPool);
        var buffer = _model.BufferPool.Rent<float>(e.Count * e.Count);
        try
        {
            BioContactHead.Compute(rows.Memory, e.Tokens.Length, _contactWeights, bias, e.First, e.Count, buffer.Memory);
            return new BioContactMap(buffer, e.Tokens.AsSpan(e.First, e.Count).ToArray());
        }
        catch
        {
            buffer.Dispose();
            throw;
        }
    }

    private List<BioVariantScore> Score(Encoded e, List<(string Text, ResolvedSubstitution[] Substitutions)> variants, BioVariantScoring method)
    {
        // Masked marginals: one pass per distinct position with that position masked; wild-type marginals: one pass over the sequence.
        var positions = method == BioVariantScoring.MaskedMarginal
            ? variants.SelectMany(v => v.Substitutions).Select(s => s.Position).Distinct().Order().ToArray()
            : [];
        var passes = new List<int[]>();
        if (method == BioVariantScoring.MaskedMarginal)
        {
            foreach (int position in positions)
            {
                var masked = (int[])e.Tokens.Clone();
                masked[e.First + position] = _maskId;
                passes.Add(masked);
            }
        }
        else
        {
            passes.Add(e.Tokens);
        }

        var results = new List<BioVariantScore>(variants.Count);
        if (passes.Count == 0)
        {
            results.AddRange(variants.Select(v => new BioVariantScore(v.Text, 0)));
            return results;
        }

        using var rows = Run(passes);
        int sequenceFloats = e.Tokens.Length * Width;
        foreach (var (text, substitutions) in variants)
        {
            double score = 0;
            foreach (var s in substitutions)
            {
                int pass = method == BioVariantScoring.MaskedMarginal ? Array.BinarySearch(positions, s.Position) : 0;
                var logits = rows.Span.Slice(pass * sequenceFloats + (e.First + s.Position) * Width, _vocabulary.Length);
                score += logits[s.Mutant] - logits[s.WildType];   // the log-sum-exp cancels in the ratio
            }

            results.Add(new BioVariantScore(text, score));
        }

        return results;
    }

    // The residue letter of every residue token; variant scoring needs one token per letter.
    private string ResidueLetters(Encoded e)
    {
        var letters = new char[e.Count];
        for (int r = 0; r < e.Count; r++)
        {
            string? piece = _tokenizer.TokenString(e.Tokens[e.First + r]);
            if (piece is not { Length: 1 } || _tokenizer.IsSpecial(e.Tokens[e.First + r]))
            {
                throw new ArgumentException($"Variant scoring needs one token per residue letter; token {r} of the sequence is '{piece}' (models over k-mer or BPE tokens have no per-letter scores).", "sequence");
            }

            letters[r] = piece[0];
        }

        return new string(letters);
    }

    private ResolvedSubstitution[] Resolve(BioVariants.Substitution[] substitutions, string residues, string variant)
    {
        var resolved = new ResolvedSubstitution[substitutions.Length];
        for (int i = 0; i < substitutions.Length; i++)
        {
            var s = substitutions[i];
            if (s.Position >= residues.Length)
            {
                throw new ArgumentException($"Variant '{variant}': position {s.Position + 1} is outside the sequence ({residues.Length} residues).", nameof(variant));
            }

            if (residues[s.Position] != s.WildType)
            {
                throw new ArgumentException($"Variant '{variant}': residue {s.Position + 1} is '{residues[s.Position]}', not '{s.WildType}'.", nameof(variant));
            }

            resolved[i] = new ResolvedSubstitution(s.Position, LetterId(s.WildType, variant), LetterId(s.Mutant, variant));
        }

        return resolved;
    }

    private int LetterId(char letter, string variant)
        => _tokenizer.TokenId(letter.ToString()) is int id && id < _vocabulary.Length ? id
            : throw new ArgumentException($"Variant '{variant}': '{letter}' is not in the model's vocabulary.", nameof(variant));

    // Normalizes over every logit row (padding rows included, like torch's log_softmax over the head) and writes the first destination.Length.
    private static void LogSoftmax(ReadOnlySpan<float> logits, Span<float> destination)
    {
        float max = float.NegativeInfinity;
        foreach (float x in logits)
        {
            max = Math.Max(max, x);
        }

        double sum = 0;
        foreach (float x in logits)
        {
            sum += Math.Exp(x - max);
        }

        float logSum = max + (float)Math.Log(sum);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = logits[i] - logSum;
        }
    }

    public void Dispose()
    {
        _runner.Dispose();
        _contacts?.Dispose();
        _gate.Dispose();
    }

    private readonly record struct Encoded(int[] Tokens, int First, int Count);

    private readonly record struct ResolvedSubstitution(int Position, int WildType, int Mutant);
}
