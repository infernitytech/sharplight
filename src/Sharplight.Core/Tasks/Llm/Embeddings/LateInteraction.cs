using System.Numerics;

namespace Sharplight.Llm.Embeddings;

/// <summary>Late-interaction scoring of multi-vector embeddings (<see cref="IMultiVectorEmbedder"/>).</summary>
public static class LateInteraction
{
    /// <summary>
    /// MaxSim (ColBERT): for every query vector the largest dot product with any document vector, summed over the query vectors. With
    /// normalized vectors each term is a cosine, so the score lies in [-Q, Q] for Q query vectors; 0 for an empty document.
    /// </summary>
    /// <param name="query">The query's vectors.</param>
    /// <param name="document">The document's vectors.</param>
    /// <returns>The score.</returns>
    /// <exception cref="ArgumentException">The vectors have different lengths.</exception>
    public static float MaxSim(MultiVectorEmbedding query, MultiVectorEmbedding document)
    {
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(document);
        if (query.Dimensions != document.Dimensions)
        {
            throw new ArgumentException($"Query vectors have {query.Dimensions} dimensions, document vectors {document.Dimensions}.", nameof(document));
        }

        if (document.Count == 0)
        {
            return 0;
        }

        float sum = 0;
        for (int i = 0; i < query.Count; i++)
        {
            var q = query.Vector(i);
            float best = float.NegativeInfinity;
            for (int j = 0; j < document.Count; j++)
            {
                best = MathF.Max(best, Dot(q, document.Vector(j)));
            }

            sum += best;
        }

        return sum;
    }

    /// <summary>Dot product of two equally long spans.</summary>
    internal static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int i = 0;
        float sum = 0;
        if (Vector.IsHardwareAccelerated && a.Length >= Vector<float>.Count)
        {
            var acc = Vector<float>.Zero;
            for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                acc += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
            }

            sum = Vector.Sum(acc);
        }

        for (; i < a.Length; i++)
        {
            sum += a[i] * b[i];
        }

        return sum;
    }
}
