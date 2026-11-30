using Sharplight.Models;

namespace Sharplight.Llm.Classification;

/// <summary>Label names and score functions of classifier heads, shared by the text and token classifiers.</summary>
internal static class ClassifierLabels
{
    /// <summary>
    /// The label names of a head with <paramref name="count"/> logits: the model's <see cref="CanonicalKeys.ClassifierLabels"/> when it has
    /// that many, else <c>LABEL_i</c> (transformers' default <c>id2label</c>).
    /// </summary>
    public static string[] Read(ModelDefinition def, int count)
    {
        if (def.SourceMetadata.TryGetValue(CanonicalKeys.ClassifierLabels, out var v) && v is string[] labels && labels.Length == count)
        {
            return labels;
        }

        return [.. Enumerable.Range(0, count).Select(i => $"LABEL_{i}")];
    }

    /// <summary>The scoring <see cref="ClassifierScoring.Auto"/> stands for: the declared activation, else sigmoid for one label and softmax otherwise.</summary>
    public static ClassifierScoring Resolve(ModelDefinition def, int count, ClassifierScoring requested)
    {
        if (requested != ClassifierScoring.Auto)
        {
            return requested;
        }

        string? declared = def.SourceMetadata.TryGetValue(CanonicalKeys.ClassifierActivation, out var a) ? a as string : null;
        return declared switch
        {
            "sigmoid" => ClassifierScoring.Sigmoid,
            "softmax" => ClassifierScoring.Softmax,
            "none" or "identity" => ClassifierScoring.None,
            _ => count == 1 ? ClassifierScoring.Sigmoid : ClassifierScoring.Softmax,
        };
    }

    /// <summary>Scores of one row of logits.</summary>
    public static float[] Score(ReadOnlySpan<float> logits, ClassifierScoring scoring)
    {
        var scores = new float[logits.Length];
        switch (scoring)
        {
            case ClassifierScoring.Sigmoid:
                for (int i = 0; i < scores.Length; i++)
                {
                    scores[i] = 1f / (1f + MathF.Exp(-logits[i]));
                }

                break;
            case ClassifierScoring.None:
                logits.CopyTo(scores);
                break;
            default:
                Softmax(logits, scores);
                break;
        }

        return scores;
    }

    /// <summary>Softmax of <paramref name="logits"/> into <paramref name="result"/> (in double, as numpy does it in the pipelines).</summary>
    public static void Softmax(ReadOnlySpan<float> logits, Span<float> result)
    {
        float max = float.NegativeInfinity;
        foreach (float l in logits)
        {
            max = Math.Max(max, l);
        }

        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            sum += Math.Exp(logits[i] - max);
        }

        for (int i = 0; i < logits.Length; i++)
        {
            result[i] = (float)(Math.Exp(logits[i] - max) / sum);
        }
    }

    /// <summary>The labels ranked by score, best first, at most <paramref name="topK"/> (0 = all); ties keep label order.</summary>
    public static TextLabelScore[] Rank(IReadOnlyList<string> labels, ReadOnlySpan<float> logits, ReadOnlySpan<float> scores, int topK)
    {
        var all = new TextLabelScore[labels.Count];
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = new TextLabelScore(i, labels[i], scores[i], logits[i]);
        }

        var ranked = all.OrderByDescending(s => s.Score).ThenBy(s => s.Index);
        return topK > 0 ? [.. ranked.Take(topK)] : [.. ranked];
    }
}
