using Sharplight.Classification;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// An entity extractor that finds one entity per text: its first word, labelled with the first entity type (score 0.9); the token count is the text
/// length. Records the texts, entity types and options of the last call.
/// </summary>
internal sealed class FakeEntityExtractor : IEntityExtractor
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.EntityExtraction, "fake-gliner", "fake");

    public int MaxEntityWords => 12;

    public int MaxEntityTypes => 4;

    public int MaxWords => 128;

    public int MaxSequenceLength => 512;

    public IReadOnlyList<string>? LastTexts { get; private set; }

    public IReadOnlyList<string>? LastEntityTypes { get; private set; }

    public EntityExtractionOptions? LastOptions { get; private set; }

    public Task<IReadOnlyList<EntityExtractionResult>> ExtractAsync(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default)
    {
        LastTexts = texts;
        LastEntityTypes = entityTypes;
        LastOptions = options ?? new EntityExtractionOptions();
        var results = new List<EntityExtractionResult>();
        foreach (var text in texts)
        {
            string word = text.Split(' ', StringSplitOptions.RemoveEmptyEntries)[0];
            int start = text.IndexOf(word, StringComparison.Ordinal);
            results.Add(new EntityExtractionResult([new TextEntity(entityTypes[0], 0.9f, word, start, start + word.Length)], text.Length));
        }

        return Task.FromResult<IReadOnlyList<EntityExtractionResult>>(results);
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
