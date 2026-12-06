using Sharplight.Bio;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A protein model for <c>/v1/bio/contacts</c>: one token per letter, contact probability 1 / (1 + |i − j|) of residues i and j, contacts only
/// while <see cref="PredictsContacts"/>; as a causal model (<see cref="IsCausal"/>, for <c>/v1/bio/likelihood</c>) every token after the first has
/// log-probability −ln 4 (a uniform DNA model). The other calls are not implemented. It records the sequences of the contact and likelihood calls.
/// </summary>
internal sealed class FakeBioSequenceModel : IBioSequenceModel
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.BioSequence, "fake-esm2", "esm");

    public string Alphabet => "protein";

    public IReadOnlyList<string> Vocabulary { get; } = ["<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C", "<mask>"];

    public string MaskToken => "<mask>";

    public int EmbeddingLength => 4;

    public int MaxSequenceLength { get; set; } = 66;

    public bool PredictsContacts { get; set; } = true;

    public bool IsCausal { get; set; }

    /// <summary>The sequences of every likelihood call.</summary>
    public List<string> LikelihoodCalls { get; } = [];

    /// <summary>The sequences of every contact call.</summary>
    public List<string> ContactCalls { get; } = [];

    public Task<BioContactMap> PredictContactsAsync(string sequence, CancellationToken cancellationToken = default)
    {
        if (!PredictsContacts)
        {
            throw new NotSupportedException("The fake model has no contact head.");
        }

        if (sequence.Length + 2 > MaxSequenceLength)
        {
            throw new ArgumentException($"The sequence has {sequence.Length + 2} tokens (special tokens included); the model accepts at most {MaxSequenceLength}.", nameof(sequence));
        }

        ContactCalls.Add(sequence);
        int length = sequence.Length;
        var values = new float[length * length];
        for (int i = 0; i < length; i++)
        {
            for (int j = 0; j < length; j++)
            {
                values[(i * length) + j] = 1f / (1 + Math.Abs(i - j));
            }
        }

        return Task.FromResult(new BioContactMap(PooledBuffer<float>.FromArray(values), [.. Enumerable.Repeat(4, length)]));
    }

    public Task<IReadOnlyList<BioSequenceLikelihood>> ScoreSequencesAsync(IReadOnlyList<string> sequences, CancellationToken cancellationToken = default)
    {
        if (!IsCausal)
        {
            throw new NotSupportedException("The fake model is not causal.");
        }

        LikelihoodCalls.AddRange(sequences);
        IReadOnlyList<BioSequenceLikelihood> result = [.. sequences.Select(s => new BioSequenceLikelihood(-(s.Length - 1) * Math.Log(4), s.Length - 1))];
        return Task.FromResult(result);
    }

    public Task<BioSequenceEmbeddingResult> EmbedAsync(IReadOnlyList<string> sequences, BioSequenceEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => throw new NotSupportedException();

    public Task<BioSequencePrediction> PredictAsync(string sequence, CancellationToken cancellationToken = default) => throw new NotSupportedException();

    public Task<IReadOnlyList<BioVariantScore>> ScoreVariantsAsync(string sequence, IReadOnlyList<string> variants, BioVariantScoringOptions? options = null,
        CancellationToken cancellationToken = default)
        => throw new NotSupportedException();

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
