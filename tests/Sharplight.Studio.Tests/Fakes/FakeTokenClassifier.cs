using Sharplight.Llm.Classification;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A token classifier that finds "Paris" (LOC) and "Ada" (PER), and records what it was asked.</summary>
internal sealed class FakeTokenClassifier : ITokenClassifier
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.TokenClassification, "fake-ner", "bert");

    public IReadOnlyList<string> Labels { get; } = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"];

    public int MaxSequenceLength => 512;

    /// <summary>The options of every request.</summary>
    public List<TokenClassificationOptions?> Requests { get; } = [];

    public Task<IReadOnlyList<TokenClassification>> ClassifyAsync(IReadOnlyList<string> texts, TokenClassificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        Requests.Add(options);
        IReadOnlyList<TokenClassification> results = [.. texts.Select(text => new TokenClassification([.. Find(text, "Ada", "PER"), .. Find(text, "Paris", "LOC")], 7))];
        return Task.FromResult(results);
    }

    private static IEnumerable<TokenEntity> Find(string text, string word, string label)
    {
        int start = text.IndexOf(word, StringComparison.Ordinal);
        if (start >= 0)
        {
            yield return new TokenEntity(label, 0.98f, word, start, start + word.Length, 1);
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
