namespace Sharplight.FeedTool;

/// <summary>
/// A model of the official feed (<c>tools/model-feed/feed-models.json</c>): a logical id (the package group, <c>gemma4-e4b</c>), the
/// verified-catalog variant its packages are built from (normally the publisher's own checkpoint) and the variants to publish.
/// </summary>
internal sealed record FeedModelDefinition
{
    /// <summary>Model id: lower case <c>[a-z0-9.-]</c> without a file format (<c>gemma4-e4b</c>, <c>qwen3.8-27b</c>); the package group id.</summary>
    public string Id { get; init; } = "";

    /// <summary>Catalog entry the variants are built from (license, publisher, verification and name come from it).</summary>
    public string Entry { get; init; } = "";

    /// <summary>Catalog variant of <see cref="Entry"/> the variants are built from unless they name their own.</summary>
    public string? Source { get; init; }

    /// <summary>Model name override (default: the catalog entry's name).</summary>
    public string? Name { get; init; }

    /// <summary>The precision quality tiers refer to (default: the entry's reference precision, else the source's quantization).</summary>
    public string? Reference { get; init; }

    /// <summary>The variants, each one package.</summary>
    public IReadOnlyList<FeedVariantDefinition> Variants { get; init; } = [];
}
