namespace Sharplight.ModelFeed.Sets;

/// <summary>
/// A recommended combination of feed models that work together for one purpose (a RAG pipeline: embedding, reranker, document parser,
/// captioner, speech recognition, ...) on a class of hardware, so a host installs and configures all of them with one action
/// (docs/model-feed.md "Model sets"). Sets live in the channel's set listing (<see cref="FeedSetListing"/>); they reference packages, they
/// are not packages themselves.
/// </summary>
public sealed record FeedModelSet
{
    /// <summary>Set id (<c>[a-z0-9.-]</c>, e.g. <c>rag-gpu-medium</c>).</summary>
    public required string Id { get; init; }

    /// <summary>Display name.</summary>
    public string? Name { get; init; }

    /// <summary>What the set is for (<see cref="FeedSetPurposes"/>).</summary>
    public required string Purpose { get; init; }

    /// <summary>One or two sentences for users: what the set does well and what it needs.</summary>
    public string? Summary { get; init; }

    /// <summary>Where the set is meant to run (<see cref="FeedSetDevices"/>): its memory figures are those of this device kind.</summary>
    public string Device { get; init; } = FeedSetDevices.Gpu;

    /// <summary>Languages the set handles well (ISO 639-1), empty for multilingual sets.</summary>
    public IReadOnlyList<string> Languages { get; init; } = [];

    /// <summary>The models of the set; a package may appear in several roles.</summary>
    public IReadOnlyList<FeedSetComponent> Components { get; init; } = [];

    /// <summary>Download bytes of the required components (each package counted once).</summary>
    public long RequiredDownload { get; init; }

    /// <summary>Memory of the required components on <see cref="Device"/> (each package counted once).</summary>
    public long RequiredMemory { get; init; }

    /// <summary>Download bytes of all components (each package counted once).</summary>
    public long Download { get; init; }

    /// <summary>Memory of all components on <see cref="Device"/> (each package counted once).</summary>
    public long Memory { get; init; }

    /// <summary>Memory of the largest required component: on a GPU set it has to fit one GPU.</summary>
    public long LargestComponentMemory { get; init; }
}
