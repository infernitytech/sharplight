using Sharplight.Llm.Embeddings;

namespace Sharplight.Studio.Services.Search;

/// <summary>An inverted index over sparse vectors (SPLADE passages): per vocabulary entry the passages that weight it, scored by dot product.</summary>
internal sealed class SparseInvertedIndex
{
    private readonly Dictionary<int, List<(int Document, float Weight)>> _postings = [];
    private readonly int _count;

    /// <param name="documents">The passages' vectors (null for a passage without one).</param>
    public SparseInvertedIndex(IReadOnlyList<SparseVector?> documents)
    {
        _count = documents.Count;
        for (int d = 0; d < documents.Count; d++)
        {
            if (documents[d] is not { } vector)
            {
                continue;
            }

            for (int i = 0; i < vector.Count; i++)
            {
                if (!_postings.TryGetValue(vector.Indices[i], out var list))
                {
                    _postings[vector.Indices[i]] = list = [];
                }

                list.Add((d, vector.Values[i]));
            }
        }
    }

    /// <summary>The <paramref name="count"/> passages with the largest dot product with <paramref name="query"/>, best first; passages sharing no entry are left out.</summary>
    /// <param name="query">The question's vector.</param>
    /// <param name="count">How many passages.</param>
    public IReadOnlyList<(int Index, float Score)> Search(SparseVector query, int count)
    {
        var scores = new float[_count];
        var touched = new bool[_count];
        for (int i = 0; i < query.Count; i++)
        {
            if (_postings.TryGetValue(query.Indices[i], out var list))
            {
                float weight = query.Values[i];
                foreach (var (document, value) in list)
                {
                    scores[document] += weight * value;
                    touched[document] = true;
                }
            }
        }

        return [.. Enumerable.Range(0, _count).Where(d => touched[d]).Select(d => (Index: d, Score: scores[d])).OrderByDescending(hit => hit.Score).ThenBy(hit => hit.Index).Take(count)];
    }
}
