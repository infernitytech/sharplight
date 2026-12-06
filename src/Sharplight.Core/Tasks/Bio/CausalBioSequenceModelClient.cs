using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Bio;

/// <summary>
/// The <see cref="IBioSequenceModel"/> of causal DNA language models (Evo 1; <see cref="CanonicalKeys.BioSequenceAlphabet"/> on a model with a
/// <see cref="WellKnown.DecodeGraph"/> and no masked-LM head): runs the language-model graph over one whole sequence at a time from reset states
/// (logits of every row and the final hidden states) and reads log-likelihoods, log-likelihood ratios and embeddings from them on the host.
/// Sequences are limited to one pass (<see cref="TaskLoadOptions.MaxBatchTokens"/> tokens).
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

    /// <summary>Compiles the language-model graph of <paramref name="model"/> for whole sequences of up to <see cref="TaskLoadOptions.MaxBatchTokens"/> tokens.</summary>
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
        MaxSequenceLength = context > 0 ? Math.Min(context, model.Options.MaxBatchTokens) : model.Options.MaxBatchTokens;
        var graph = def.Graph(WellKnown.DecodeGraph);
        _compiled = model.Compile(graph, new Dictionary<string, long> { [RowsSymbol] = MaxSequenceLength }, MaxSequenceLength, contextLength: MaxSequenceLength);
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
            throw new ArgumentException($"The sequence has {tokens.Length} tokens; the model accepts at most {MaxSequenceLength} in one pass.", nameof(sequence));
        }

        if (tokens.Length == 0)
        {
            throw new ArgumentException("The sequence is empty.", nameof(sequence));
        }

        int first = _tokenizer.AddBos ? 1 : 0;
        int count = tokens.Length - first - (_tokenizer.AddEos ? 1 : 0);
        return new Encoded(tokens, first, Math.Max(0, count));
    }

    // One pass over the whole sequence from reset states: the logits of every row and, when asked, the final hidden states.
    private void Forward(int[] tokens, Span<float> logits, Span<float> hidden)
    {
        int n = tokens.Length;
        var positions = new int[n];
        for (int t = 0; t < n; t++)
        {
            positions[t] = t;
        }

        _compiled.SetInput<int>(_tokens, tokens);
        _compiled.SetInput<int>(_positions, positions);
        _compiled.SetInput<int>(_rows, positions);
        _run.Symbols[WellKnown.TokenSymbol] = n;
        _run.Symbols[RowsSymbol] = n;
        _run.Scalars[WellKnown.PastScalar] = 0;
        _compiled.ResetState();
        _compiled.Run(_run);
        if (!logits.IsEmpty)
        {
            _compiled.GetOutput<float>("logits", logits);
        }

        if (!hidden.IsEmpty)
        {
            _compiled.GetOutput<float>("hidden", hidden);
        }
    }

    private BioSequenceLikelihood Likelihood(Encoded e)
    {
        int n = e.Tokens.Length;
        int v = _vocabulary.Length;
        using var logits = _model.BufferPool.Rent<float>(n * v);
        Forward(e.Tokens, logits.Span, []);
        double sum = 0;
        for (int t = 1; t < n; t++)
        {
            var row = logits.Span.Slice((t - 1) * v, v);
            sum += row[e.Tokens[t]] - BioResidues.LogSumExp(row);
        }

        return new BioSequenceLikelihood(sum, n - 1);
    }

    private BioSequenceEmbeddingResult Embed(List<Encoded> encoded, bool includeResidues)
    {
        var embeddings = new List<BioSequenceEmbedding>(encoded.Count);
        try
        {
            foreach (var e in encoded)
            {
                using var hidden = _model.BufferPool.Rent<float>(e.Tokens.Length * _hidden);
                Forward(e.Tokens, [], hidden.Span);
                var buffer = _model.BufferPool.Rent<float>(_hidden * (includeResidues ? 1 + e.Count : 1));
                var mean = new double[_hidden];
                for (int r = 0; r < e.Count; r++)
                {
                    var row = hidden.Span.Slice((e.First + r) * _hidden, _hidden);
                    for (int h = 0; h < _hidden; h++)
                    {
                        mean[h] += row[h];
                    }

                    if (includeResidues)
                    {
                        row.CopyTo(buffer.Span[((1 + r) * _hidden)..]);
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

    public void Dispose()
    {
        _compiled.Dispose();
        _gate.Dispose();
    }

    private readonly record struct Encoded(int[] Tokens, int First, int Count);
}
