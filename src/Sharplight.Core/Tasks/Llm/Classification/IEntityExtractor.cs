using Sharplight.Tasks;

namespace Sharplight.Llm.Classification;

/// <summary>
/// Zero-shot entity extraction (kind <see cref="Models.ModelKinds.EntityExtraction"/>): finds the spans of a text that are entities of the
/// entity types the caller names (free-form labels such as "person", "date of birth", "medication"), with GLiNER models (span mode markerV0 or
/// token_level on a DeBERTa-v3 backbone, the model's <see cref="Models.WellKnown.ExtractEntitiesGraph"/>). The text is split into words (GLiNER's
/// word splitter), every span of up to <see cref="MaxEntityWords"/> words is scored against every type (a sigmoid probability; token-level
/// models score every word as start / end / inside of a type and a span by its weakest word), and spans above the threshold are
/// kept greedily by score the way the <c>gliner</c> package's <c>predict_entities</c> does it (flat: no overlaps). Texts longer than
/// <see cref="MaxWords"/> words or the model's token limit are read in consecutive word windows. Follows the task-client pattern of every model
/// kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddEntityExtractor(o => { o.ModelPath = "gliner_small-v2.1"; o.Devices = [slot]; });
/// var gliner = provider.GetRequiredService&lt;IEntityExtractor&gt;();
/// var results = await gliner.ExtractAsync(["Cristiano Ronaldo was born in Funchal, Portugal."], ["person", "location"]);
/// // results[0].Entities: person "Cristiano Ronaldo" [0, 17), location "Funchal" [30, 37), location "Portugal" [39, 47)
/// </code>
/// </example>
public interface IEntityExtractor : ITaskClient
{
    /// <summary>Longest entity in words (GLiNER's <c>max_width</c>; token-level models: <see cref="MaxWords"/>).</summary>
    public int MaxEntityWords { get; }

    /// <summary>Most entity types per request (the graph's type capacity).</summary>
    public int MaxEntityTypes { get; }

    /// <summary>Most words read in one pass (GLiNER's <c>max_len</c>, at most what fits <see cref="MaxSequenceLength"/>).</summary>
    public int MaxWords { get; }

    /// <summary>Longest pass in tokens (entity type prompt, text and special tokens): the model's limit, at most <see cref="TaskLoadOptions.MaxBatchTokens"/>.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Extracts the entities of <paramref name="entityTypes"/> from every text; results are in input order.</summary>
    /// <param name="texts">The texts.</param>
    /// <param name="entityTypes">The entity types to look for (at least one; the same for every text).</param>
    /// <param name="options">Threshold and overlap rules, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Cancels the request before it runs.</param>
    /// <returns>One result per text.</returns>
    /// <exception cref="ArgumentException">No entity type, more than <see cref="MaxEntityTypes"/>, an empty entity type, or a prompt of entity types that leaves no room for text.</exception>
    public Task<IReadOnlyList<EntityExtraction>> ExtractAsync(IReadOnlyList<string> texts, IReadOnlyList<string> entityTypes,
        EntityExtractionOptions? options = null, CancellationToken cancellationToken = default);
}
