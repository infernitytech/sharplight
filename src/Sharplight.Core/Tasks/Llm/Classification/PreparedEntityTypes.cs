namespace Sharplight.Llm.Classification;

/// <summary>
/// Entity types prepared once by <see cref="IEntityExtractor.PrepareEntityTypesAsync"/> for many requests: with a bi-encoder GLiNER model
/// (<see cref="IEntityExtractor.PrecomputesEntityTypes"/>) they carry the types' embeddings, so the label encoder does not run again; with
/// other models they are the type names. Valid for the extractor that prepared them (another extractor reads only <see cref="Names"/>).
/// </summary>
public sealed class PreparedEntityTypes
{
    internal PreparedEntityTypes(IReadOnlyList<string> names, object? owner = null, float[]? embeddings = null, int width = 0)
    {
        Names = names;
        Owner = owner;
        Embeddings = embeddings;
        Width = width;
    }

    /// <summary>The entity types in the order the results name them.</summary>
    public IReadOnlyList<string> Names { get; }

    /// <summary>Whether the types carry precomputed embeddings (bi-encoder models).</summary>
    public bool HasEmbeddings => Embeddings is not null;

    /// <summary>The extractor the embeddings belong to.</summary>
    internal object? Owner { get; }

    /// <summary>The type representations [<see cref="Names"/>.Count, <see cref="Width"/>] the span head scores against.</summary>
    internal float[]? Embeddings { get; }

    /// <summary>Width of one type representation.</summary>
    internal int Width { get; }
}
