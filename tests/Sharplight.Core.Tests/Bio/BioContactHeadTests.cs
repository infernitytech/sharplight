using Sharplight.Bio;
using Xunit;

namespace Sharplight.Core.Tests.Bio;

/// <summary>
/// <see cref="BioContactHead"/> (#1828) against a direct transcription of transformers' <c>EsmContactPredictionHead</c> on one unpadded sequence:
/// full attention probabilities per channel, the special tokens' rows and columns cut, symmetrize, average product correction, logistic regression.
/// </summary>
public class BioContactHeadTests
{
    [Fact]
    public void MatchesTheEsmContactHead()
    {
        const int tokens = 9, channels = 6, dim = 5, first = 1, count = tokens - 2;
        var random = new Random(1828);
        var rows = new float[tokens * channels * 2 * dim];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var weights = Enumerable.Range(0, channels).Select(_ => (float)(random.NextDouble() * 4 - 2)).ToArray();
        const float bias = -0.3f;
        var actual = new float[count * count];
        BioContactHead.Compute(rows, tokens, weights, bias, first, count, actual);

        int width = channels * 2 * dim;
        var logits = new double[count, count];
        for (int c = 0; c < channels; c++)
        {
            // Probabilities over every key, then the residue block.
            var p = new double[tokens, tokens];
            for (int i = 0; i < tokens; i++)
            {
                var scores = new double[tokens];
                for (int j = 0; j < tokens; j++)
                {
                    for (int d = 0; d < dim; d++)
                    {
                        scores[j] += (double)rows[i * width + c * 2 * dim + d] * rows[j * width + c * 2 * dim + dim + d];
                    }
                }

                double max = scores.Max();
                double total = scores.Sum(s => Math.Exp(s - max));
                for (int j = 0; j < tokens; j++)
                {
                    p[i, j] = Math.Exp(scores[j] - max) / total;
                }
            }

            var x = new double[count, count];
            for (int i = 0; i < count; i++)
            {
                for (int j = 0; j < count; j++)
                {
                    x[i, j] = p[first + i, first + j] + p[first + j, first + i];
                }
            }

            var a1 = new double[count];
            var a2 = new double[count];
            double a12 = 0;
            for (int i = 0; i < count; i++)
            {
                for (int j = 0; j < count; j++)
                {
                    a1[i] += x[i, j];
                    a2[j] += x[i, j];
                    a12 += x[i, j];
                }
            }

            for (int i = 0; i < count; i++)
            {
                for (int j = 0; j < count; j++)
                {
                    logits[i, j] += weights[c] * (x[i, j] - a1[i] * a2[j] / a12);
                }
            }
        }

        for (int i = 0; i < count; i++)
        {
            for (int j = 0; j < count; j++)
            {
                double expected = 1 / (1 + Math.Exp(-(logits[i, j] + bias)));
                Assert.Equal(expected, actual[i * count + j], 5);
                Assert.Equal(actual[i * count + j], actual[j * count + i], 6);
            }
        }
    }

    [Fact]
    public void RejectsMismatchedLengths()
    {
        Assert.Throws<ArgumentException>(() => BioContactHead.Compute(new float[30], 3, new float[2], 0, 1, 1, new float[1]));   // 10 floats per row: not 2·2·D
        Assert.Throws<ArgumentException>(() => BioContactHead.Compute(new float[24], 3, new float[2], 0, 1, 3, new float[9]));   // residues past the end
    }
}
