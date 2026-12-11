using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// The answer of every <see cref="ISpokenLanguageIdentifier"/> from per-language logits: the request's candidates matched to the model's languages
/// (<see cref="SpokenLanguageIdentificationOptions.Candidates"/>) and the softmax over all languages or the candidates, best first.
/// </summary>
internal static class SpokenLanguageRanking
{
    /// <summary>
    /// The model's languages each candidate names (the first candidate of a language wins), with the candidate's own spelling; null for every language.
    /// </summary>
    /// <exception cref="ArgumentException">No candidate is one of <paramref name="languages"/>.</exception>
    public static List<(int Index, string Label)>? Candidates(IReadOnlyCollection<string>? candidates, IReadOnlyList<string> languages)
    {
        if (candidates is null)
        {
            return null;
        }

        var matched = new List<(int Index, string Label)>();
        foreach (string candidate in candidates)
        {
            ArgumentNullException.ThrowIfNull(candidate, nameof(candidates));
            if (SpeechLanguages.TryMatch(candidate, languages, out string? code))
            {
                int index = IndexOf(languages, code);
                if (index >= 0 && !matched.Exists(m => m.Index == index))
                {
                    matched.Add((index, candidate));
                }
            }
        }

        return matched.Count > 0
            ? matched
            : throw new ArgumentException($"None of the candidate languages ({string.Join(", ", candidates)}) is one of the model's {languages.Count} languages.", nameof(candidates));
    }

    /// <summary>The softmax over all languages or the candidates, best first (ties: model order), cut to <paramref name="topK"/> (0: all).</summary>
    /// <param name="logits">One logit per language of <paramref name="languages"/>.</param>
    /// <param name="languages">The model's languages.</param>
    /// <param name="candidates">The matched candidates (<see cref="Candidates"/>), or null for every language.</param>
    /// <param name="topK">How many results (0: all).</param>
    public static List<LabelScore> Rank(float[] logits, IReadOnlyList<string> languages, List<(int Index, string Label)>? candidates, int topK)
    {
        var entries = candidates ?? [.. languages.Select((code, i) => (i, code))];
        double peak = entries.Max(e => (double)logits[e.Index]);
        double total = entries.Sum(e => Math.Exp(logits[e.Index] - peak));
        var ranked = entries
            .Select(e => new LabelScore(e.Index, e.Label, (float)(Math.Exp(logits[e.Index] - peak) / total), logits[e.Index]))
            .OrderByDescending(s => s.Score)
            .ThenBy(s => s.Index);
        return [.. topK > 0 ? ranked.Take(topK) : ranked];
    }

    private static int IndexOf(IReadOnlyList<string> languages, string? code)
    {
        for (int i = 0; i < languages.Count; i++)
        {
            if (languages[i] == code)
            {
                return i;
            }
        }

        return -1;
    }
}
