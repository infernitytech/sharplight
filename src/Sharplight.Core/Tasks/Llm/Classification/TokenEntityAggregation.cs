namespace Sharplight.Llm.Classification;

/// <summary>
/// Merges per-token label scores into entities exactly as the transformers token-classification pipeline does (<c>aggregate</c>,
/// <c>aggregate_words</c>, <c>group_entities</c>): <see cref="TokenAggregation.None"/> keeps every token, <see cref="TokenAggregation.Simple"/>
/// groups adjacent tokens of one entity type, the word strategies first pick one label per word. A label "B-X" starts an entity of type X,
/// "I-X" continues one, any other label is its own type and continues a run of the same label.
/// </summary>
internal static class TokenEntityAggregation
{
    /// <summary>One token: its span, its label scores and whether it continues the word before it.</summary>
    public readonly record struct ScoredToken(int Index, int Start, int End, float[] Scores, bool IsSubword);

    /// <summary>The entities of <paramref name="tokens"/> (special tokens already removed), labels in <paramref name="ignore"/> left out.</summary>
    public static List<TokenEntity> Aggregate(string text, IReadOnlyList<ScoredToken> tokens, IReadOnlyList<string> labels, TokenAggregation strategy, IReadOnlyCollection<string> ignore)
    {
        List<TokenEntity> entities;
        if (strategy is TokenAggregation.None or TokenAggregation.Simple)
        {
            entities = [.. tokens.Select(t => Entity(text, t.Index, t.Start, t.End, t.Scores, labels))];
        }
        else
        {
            entities = [];
            int first = 0;
            for (int i = 1; i <= tokens.Count; i++)
            {
                if (i == tokens.Count || !tokens[i].IsSubword)
                {
                    if (i > first)
                    {
                        entities.Add(Word(text, tokens, first, i, labels, strategy));
                    }

                    first = i;
                }
            }
        }

        if (strategy == TokenAggregation.None)
        {
            return [.. entities.Where(e => !ignore.Contains(e.Label))];
        }

        return [.. Group(text, entities).Where(e => !ignore.Contains(e.Label))];
    }

    private static TokenEntity Entity(string text, int index, int start, int end, float[] scores, IReadOnlyList<string> labels)
    {
        int best = ArgMax(scores);
        return new TokenEntity(labels[best], scores[best], text[start..end], start, end, index);
    }

    // aggregate_word: one label for the tokens [first, last) of a word.
    private static TokenEntity Word(string text, IReadOnlyList<ScoredToken> tokens, int first, int last, IReadOnlyList<string> labels, TokenAggregation strategy)
    {
        float[] scores;
        switch (strategy)
        {
            case TokenAggregation.First:
                scores = tokens[first].Scores;
                break;
            case TokenAggregation.Max:
                scores = tokens[first].Scores;
                for (int i = first + 1; i < last; i++)
                {
                    if (tokens[i].Scores.Max() > scores.Max())
                    {
                        scores = tokens[i].Scores;
                    }
                }

                break;
            default:
                scores = new float[labels.Count];
                for (int c = 0; c < scores.Length; c++)
                {
                    double sum = 0;
                    for (int i = first; i < last; i++)
                    {
                        sum += tokens[i].Scores[c];
                    }

                    scores[c] = (float)(sum / (last - first));
                }

                break;
        }

        return Entity(text, tokens[first].Index, tokens[first].Start, tokens[last - 1].End, scores, labels);
    }

    // group_entities: adjacent entities of one type, a B- tag starts a new group.
    private static IEnumerable<TokenEntity> Group(string text, List<TokenEntity> entities)
    {
        int first = 0;
        for (int i = 1; i <= entities.Count; i++)
        {
            if (i < entities.Count)
            {
                var (bi, tag) = Tag(entities[i].Label);
                var (_, lastTag) = Tag(entities[i - 1].Label);
                if (tag == lastTag && bi != 'B')
                {
                    continue;
                }
            }

            if (i > first)
            {
                yield return GroupOf(text, entities, first, i);
            }

            first = i;
        }
    }

    // group_sub_entities: the type without its B- / I- prefix, the mean score, the span from the first to the last.
    private static TokenEntity GroupOf(string text, List<TokenEntity> entities, int first, int last)
    {
        string label = entities[first].Label;
        int dash = label.IndexOf('-', StringComparison.Ordinal);
        string type = dash >= 0 ? label[(dash + 1)..] : label;
        double sum = 0;
        for (int i = first; i < last; i++)
        {
            sum += entities[i].Score;
        }

        int start = entities[first].Start;
        int end = entities[last - 1].End;
        return new TokenEntity(type, (float)(sum / (last - first)), text[start..end], start, end, entities[first].TokenIndex);
    }

    // get_tag: "B-X" → (B, X), "I-X" → (I, X), anything else → (I, label).
    private static (char Bi, string Tag) Tag(string label)
        => label.StartsWith("B-", StringComparison.Ordinal) ? ('B', label[2..])
         : label.StartsWith("I-", StringComparison.Ordinal) ? ('I', label[2..])
         : ('I', label);

    private static int ArgMax(float[] v)
    {
        int best = 0;
        for (int i = 1; i < v.Length; i++)
        {
            if (v[i] > v[best])
            {
                best = i;
            }
        }

        return best;
    }
}
