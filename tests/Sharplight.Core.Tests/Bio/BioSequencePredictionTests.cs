using Sharplight.Bio;
using Xunit;

namespace Sharplight.Core.Tests.Bio;

/// <summary><see cref="BioSequencePrediction.MostLikelySequence"/> over single letters (ESM), k-mers (Nucleotide Transformer) and overlapping k-mers (DNABERT).</summary>
public sealed class BioSequencePredictionTests
{
    // One row per position: log-probability 0 for the chosen entry, -10 for the others.
    private static BioSequencePrediction Predict(string[] vocabulary, int[] best, int overlappingKmer = 0)
    {
        var values = new float[best.Length * vocabulary.Length];
        Array.Fill(values, -10f);
        for (int p = 0; p < best.Length; p++)
        {
            values[p * vocabulary.Length + best[p]] = 0f;
        }

        return new BioSequencePrediction(PooledBuffer<float>.FromArray(values), vocabulary, [.. Enumerable.Range(0, best.Length)], overlappingKmer);
    }

    [Fact]
    public void SingleLettersAreJoined()
    {
        // The <mask> entry wins at position 2, but only residue entries count there: the next best (all -10) is the first, L.
        using var prediction = Predict(["<cls>", "<mask>", "L", "A", "G"], [2, 3, 1, 4]);
        Assert.Equal("LALG", prediction.MostLikelySequence());
    }

    [Fact]
    public void KmersAreJoinedWhole()
    {
        using var prediction = Predict(["<cls>", "<mask>", "ACGTAC", "GGGTTT", "A", "C"], [2, 3, 5]);
        Assert.Equal("ACGTACGGGTTTC", prediction.MostLikelySequence());
    }

    [Fact]
    public void OverlappingKmersAddOneLetterEach()
    {
        // ACGTAC, CGTACG, GTACGT → ACGTACGT.
        using var prediction = Predict(["[CLS]", "[MASK]", "ACGTAC", "CGTACG", "GTACGT"], [2, 3, 4], overlappingKmer: 6);
        Assert.Equal("ACGTACGT", prediction.MostLikelySequence());
    }
}
