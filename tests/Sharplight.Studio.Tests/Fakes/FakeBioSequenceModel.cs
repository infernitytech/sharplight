using Sharplight.Bio;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A protein model with ESM-2's vocabulary and simple, checkable outputs: the embedding mean is <c>[residues, 1, 2, 3]</c> and residue row r is
/// <c>[r, r + 0.5, 0, 0]</c>; the prediction gives the input letter (L at a mask) 80 % and the rest evenly; a substitution scores
/// (mutant − wild type) / 10 in character codes; the contact probability of residues i and j is 1 / (1 + |i − j|) (while <see cref="PredictsContacts"/>).
/// As a causal model (<see cref="IsCausal"/>, like Evo) every token after the first has log-probability −ln 4. It records the calls.
/// </summary>
internal sealed class FakeBioSequenceModel : IBioSequenceModel
{
    public const int Dimensions = 4;

    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.BioSequence, "fake-esm2", "esm");

    public string Alphabet { get; set; } = "protein";

    public bool IsCausal { get; set; }

    /// <summary>The sequences of every likelihood call.</summary>
    public List<string> LikelihoodCalls { get; } = [];

    public IReadOnlyList<string> Vocabulary { get; } =
        ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>", "<mask>"];

    public string MaskToken => "<mask>";

    public int EmbeddingLength => Dimensions;

    public int MaxSequenceLength { get; set; } = 1026;

    /// <summary>When set, scoring throws it.</summary>
    public Exception? Failure { get; set; }

    /// <summary>The variant lists of every scoring call.</summary>
    public List<IReadOnlyList<string>> ScoreCalls { get; } = [];

    /// <summary>The options of every scoring call.</summary>
    public List<BioVariantScoringOptions?> ScoreOptions { get; } = [];

    /// <summary>The sequences of every prediction.</summary>
    public List<string> Predicted { get; } = [];

    public Task<BioSequenceEmbeddingResult> EmbedAsync(IReadOnlyList<string> sequences, BioSequenceEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var embeddings = new List<BioSequenceEmbedding>();
        foreach (string sequence in sequences)
        {
            int count = Residues(sequence).Count;
            bool rows = options?.IncludeResidues == true;
            var values = new float[Dimensions * (rows ? 1 + count : 1)];
            values[0] = count;
            values[1] = 1;
            values[2] = 2;
            values[3] = 3;
            for (int r = 0; rows && r < count; r++)
            {
                values[(1 + r) * Dimensions] = r;
                values[((1 + r) * Dimensions) + 1] = r + 0.5f;
            }

            embeddings.Add(new BioSequenceEmbedding(PooledBuffer<float>.FromArray(values), Dimensions, [.. Enumerable.Range(4, count)]));
        }

        return Task.FromResult(new BioSequenceEmbeddingResult(embeddings));
    }

    public Task<IReadOnlyList<BioSequenceLikelihood>> ScoreSequencesAsync(IReadOnlyList<string> sequences, CancellationToken cancellationToken = default)
    {
        if (!IsCausal)
        {
            throw new NotSupportedException("The fake model is not causal.");
        }

        LikelihoodCalls.AddRange(sequences);
        IReadOnlyList<BioSequenceLikelihood> result = [.. sequences.Select(s => new BioSequenceLikelihood(-(Residues(s).Count - 1) * Math.Log(4), Residues(s).Count - 1))];
        return Task.FromResult(result);
    }

    public Task<BioSequencePrediction> PredictAsync(string sequence, CancellationToken cancellationToken = default)
    {
        Predicted.Add(sequence);
        var residues = Residues(sequence);
        int v = Vocabulary.Count;
        var values = new float[residues.Count * v];
        float rest = MathF.Log(0.2f / (v - 1));
        for (int p = 0; p < residues.Count; p++)
        {
            string target = residues[p] == MaskToken ? "L" : residues[p];
            for (int i = 0; i < v; i++)
            {
                values[(p * v) + i] = Vocabulary[i] == target ? MathF.Log(0.8f) : rest;
            }
        }

        return Task.FromResult(new BioSequencePrediction(PooledBuffer<float>.FromArray(values), Vocabulary, [.. Enumerable.Range(4, residues.Count)]));
    }

    public Task<IReadOnlyList<BioVariantScore>> ScoreVariantsAsync(string sequence, IReadOnlyList<string> variants, BioVariantScoringOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ScoreCalls.Add([.. variants]);
        ScoreOptions.Add(options);
        if (Failure is { } failure)
        {
            throw failure;
        }

        var scores = new List<BioVariantScore>();
        foreach (string variant in variants)
        {
            double score = 0;
            foreach (string part in variant.Split(':'))
            {
                int position = int.Parse(part[1..^1], System.Globalization.CultureInfo.InvariantCulture) - 1;
                if (sequence[position] != part[0])
                {
                    throw new ArgumentException($"Variant '{variant}': residue {position + 1} is '{sequence[position]}', not '{part[0]}'.", nameof(variants));
                }

                score += (part[^1] - part[0]) / 10.0;
            }

            scores.Add(new BioVariantScore(variant, score));
        }

        return Task.FromResult<IReadOnlyList<BioVariantScore>>(scores);
    }

    private static List<string> Residues(string sequence) => Sharplight.Studio.Models.BioSequenceInput.Residues(sequence);

    public bool PredictsContacts { get; set; } = true;

    /// <summary>The sequences of every contact prediction.</summary>
    public List<string> ContactCalls { get; } = [];

    /// <summary>When set, a contact prediction waits for it (to test cancelling a slow map).</summary>
    public TaskCompletionSource? ContactGate { get; set; }

    /// <summary>Contact maps returned so far (to check that an abandoned one is disposed).</summary>
    public List<BioContactMap> ContactMaps { get; } = [];

    public async Task<BioContactMap> PredictContactsAsync(string sequence, CancellationToken cancellationToken = default)
    {
        if (!PredictsContacts)
        {
            throw new NotSupportedException("The fake model has no contact head.");
        }

        ContactCalls.Add(sequence);
        if (ContactGate is { } gate)
        {
            // Like the engine: the token only cancels before the work runs.
            await gate.Task.ConfigureAwait(false);
        }

        int count = Residues(sequence).Count;
        var values = new float[count * count];
        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < count; j++)
            {
                values[(i * count) + j] = 1f / (1 + Math.Abs(i - j));
            }
        }

        var map = new BioContactMap(PooledBuffer<float>.FromArray(values), [.. Enumerable.Range(4, count)]);
        ContactMaps.Add(map);
        return map;
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
