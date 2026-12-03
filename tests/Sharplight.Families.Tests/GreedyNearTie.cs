using Sharplight.Llm.Serving;

namespace Sharplight.Families.Tests;

/// <summary>
/// Greedy comparisons that tolerate near-ties (#163, #525): two runs that compute the same logits through paths that round differently
/// (another row count, a GEMM where the reference ran a matvec) may pick different tokens where the reference's best candidates are
/// closer than the rounding moves them. Each run must request <see cref="TopAlternatives"/> alternatives per token.
/// </summary>
internal static class GreedyNearTie
{
    /// <summary>Alternatives per token the runs request (<c>TopLogprobs</c>): a near-tie may involve more than two candidates.</summary>
    public const int TopAlternatives = 5;

    /// <summary>
    /// Asserts that <paramref name="actual"/> decodes the reference's greedy tokens. With <paramref name="nearTie"/> &gt; 0 the two may
    /// part at a position where the actual token is one of the reference's alternatives and its reference logprob is less than
    /// <paramref name="nearTie"/> below the best one (any rank, not only the runner-up: three candidates can lie within the rounding);
    /// the continuations differ from there on, so the comparison stops.
    /// </summary>
    public static void AssertSameGreedy(
        IReadOnlyList<int> expected, IReadOnlyList<IReadOnlyList<TokenAlternative>> expectedAlternatives, IReadOnlyList<int> actual, double nearTie, string what = "")
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            if (expected[i] == actual[i])
            {
                continue;
            }

            var alt = expectedAlternatives[i];
            int picked = alt.ToList().FindIndex(a => a.Id == actual[i]);
            double margin = picked < 0 ? double.PositiveInfinity : alt[0].Logprob - alt[picked].Logprob;
            Assert.True(nearTie > 0 && margin < nearTie,
                $"{what}token {i}: {actual[i]} instead of {expected[i]} (reference margin {margin:F4}, near-tie bound {nearTie}; reference alternatives "
                + $"[{string.Join(", ", alt.Select(a => $"{a.Id}: {a.Logprob:F4}"))}]); expected [{string.Join(", ", expected)}], actual [{string.Join(", ", actual)}]");
            return;
        }
    }
}
