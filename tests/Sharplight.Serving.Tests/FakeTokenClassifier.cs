using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A token classifier that tags every capitalized word as a person (<c>B-PER</c>; <c>PER</c> once aggregated) and the rest as <c>O</c>; one token per
/// word. Records the options of every call.
/// </summary>
internal sealed class FakeTokenClassifier : ITokenClassifier
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.TokenClassification, "fake-ner", "fake");

    public IReadOnlyList<string> Labels { get; } = ["O", "B-PER"];

    public int MaxSequenceLength => 64;

    public List<TokenClassificationOptions> Calls { get; } = [];

    public Task<IReadOnlyList<TokenClassificationResult>> ClassifyAsync(IReadOnlyList<string> texts, TokenClassificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        options ??= new TokenClassificationOptions();
        Calls.Add(options);
        var results = new List<TokenClassificationResult>();
        foreach (var text in texts)
        {
            var entities = new List<TextEntity>();
            int index = 0;
            int words = 0;
            int position = 0;
            foreach (var word in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                int start = text.IndexOf(word, position, StringComparison.Ordinal);
                position = start + word.Length;
                string label = char.IsUpper(word[0]) ? (options.Aggregation == TokenAggregation.None ? "B-PER" : "PER") : "O";
                if (!options.IgnoreLabels.Contains(label))
                {
                    entities.Add(new TextEntity(label, 0.75f, word, start, position, index));
                }

                index++;
                words++;
            }

            results.Add(new TokenClassificationResult(entities, words + 2));
        }

        return Task.FromResult<IReadOnlyList<TokenClassificationResult>>(results);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
