using Sharplight.Tokenizers;

namespace Sharplight.Bio;

/// <summary>
/// Residue-level helpers of the biological sequence clients (masked: <see cref="BioSequenceModelClient"/>, causal:
/// <see cref="CausalBioSequenceModelClient"/>): residue letters of a tokenized sequence, variants resolved to token ids, log-softmax.
/// </summary>
internal static class BioResidues
{
    /// <summary>The residue letter of every token of <paramref name="residueTokens"/>; variant scoring needs one token per letter.</summary>
    /// <exception cref="ArgumentException">A token is special or not a single letter (k-mer or BPE models).</exception>
    public static string Letters(ITokenizer tokenizer, ReadOnlySpan<int> residueTokens)
    {
        var letters = new char[residueTokens.Length];
        for (int r = 0; r < residueTokens.Length; r++)
        {
            string? piece = tokenizer.TokenString(residueTokens[r]);
            if (piece is not { Length: 1 } || tokenizer.IsSpecial(residueTokens[r]))
            {
                throw new ArgumentException($"Variant scoring needs one token per residue letter; token {r} of the sequence is '{piece}' (models over k-mer or BPE tokens have no per-letter scores).", "sequence");
            }

            letters[r] = piece[0];
        }

        return new string(letters);
    }

    /// <summary>The substitutions of <paramref name="variant"/> checked against <paramref name="residues"/>, with the token ids of both letters.</summary>
    /// <exception cref="ArgumentException">A position is outside the sequence, a wild-type letter differs, or a letter is not in the first <paramref name="vocabulary"/> ids.</exception>
    public static Substitution[] Resolve(ITokenizer tokenizer, int vocabulary, BioVariants.Substitution[] substitutions, string residues, string variant)
    {
        var resolved = new Substitution[substitutions.Length];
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

            resolved[i] = new Substitution(s.Position, LetterId(tokenizer, vocabulary, s.WildType, variant), LetterId(tokenizer, vocabulary, s.Mutant, variant));
        }

        return resolved;
    }

    private static int LetterId(ITokenizer tokenizer, int vocabulary, char letter, string variant)
        => tokenizer.TokenId(letter.ToString()) is int id && id < vocabulary ? id
            : throw new ArgumentException($"Variant '{variant}': '{letter}' is not in the model's vocabulary.", nameof(variant));

    /// <summary>
    /// Writes the first <c>destination.Length</c> entries of log softmax(<paramref name="logits"/>) to <paramref name="destination"/>: normalized over
    /// every logit row (padding rows of the head included, like torch's log_softmax over the head's output).
    /// </summary>
    public static void LogSoftmax(ReadOnlySpan<float> logits, Span<float> destination)
    {
        float logSum = LogSumExp(logits);
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] = logits[i] - logSum;
        }
    }

    /// <summary>log Σ exp(<paramref name="logits"/>), accumulated in double.</summary>
    public static float LogSumExp(ReadOnlySpan<float> logits)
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

        return max + (float)Math.Log(sum);
    }

    /// <summary>A substitution at a 0-based residue position, with the token ids of the wild-type and mutant letters.</summary>
    public readonly record struct Substitution(int Position, int WildType, int Mutant);
}
