using Sharplight.Classification;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// An entity extractor that finds "Ada Lovelace" (the first entity type), "Paris" (the second, or the first when there is one) and "1835" (the third),
/// and records the entity types and options of the last request.
/// </summary>
internal sealed class FakeEntityExtractor : IEntityExtractor
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.EntityExtraction, "fake-gliner", "gliner");

    public int MaxEntityWords => 12;

    public int MaxEntityTypes => 64;

    public int MaxWords => 384;

    public int MaxSequenceLength => 512;

    /// <summary>Whether it acts as a GLiNER bi-encoder (<see cref="IEntityExtractor.PrecomputesEntityTypes"/>).</summary>
    public bool PrecomputesEntityTypes { get; init; }

    /// <summary>The entity types of the last request.</summary>
    public IReadOnlyList<string>? EntityTypes { get; private set; }

    /// <summary>The options of the last request.</summary>
    public EntityExtractionOptions? Options { get; private set; }

    public Task<IReadOnlyList<EntityExtractionResult>> ExtractAsync(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default)
    {
        EntityTypes = entityTypes;
        Options = options;
        string Type(int i) => entityTypes[Math.Min(i, entityTypes.Count - 1)];
        IReadOnlyList<EntityExtractionResult> results =
        [
            .. texts.Select(text => new EntityExtractionResult(
                [.. Find(text, "Ada Lovelace", Type(0)), .. Find(text, "Paris", Type(1)), .. (entityTypes.Count > 2 ? Find(text, "1835", Type(2)) : [])], 11)),
        ];
        return Task.FromResult(results);
    }

    private static IEnumerable<TextEntity> Find(string text, string words, string label)
    {
        int start = text.IndexOf(words, StringComparison.Ordinal);
        if (start >= 0)
        {
            yield return new TextEntity(label, 0.9f, words, start, start + words.Length);
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
