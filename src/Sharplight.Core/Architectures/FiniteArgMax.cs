using Sharplight.Llm;

namespace Sharplight.Architectures;

/// <summary>Greedy token choice over a logits row.</summary>
internal static class FiniteArgMax
{
    /// <summary>Index of the largest finite value (the first on ties); throws <see cref="InvalidLogitsException"/> when no entry is finite.</summary>
    internal static int Of(ReadOnlySpan<float> logits)
    {
        int best = -1;
        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (float.IsFinite(logits[i]) && (best < 0 || logits[i] > max))
            {
                best = i;
                max = logits[i];
            }
        }

        return best >= 0 ? best : throw new InvalidLogitsException();
    }
}
