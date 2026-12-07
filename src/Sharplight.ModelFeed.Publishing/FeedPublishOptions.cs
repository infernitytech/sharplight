namespace Sharplight.ModelFeed.Publishing;

/// <summary>Options of <see cref="FeedPublisher"/>.</summary>
public sealed record FeedPublishOptions
{
    /// <summary>The channel to publish to (<see cref="FeedChannels.Unstable"/> for new versions), or <see langword="null"/> for a feed without channels.</summary>
    public string? Channel { get; init; }

    /// <summary>Feed name in the service index.</summary>
    public string Name { get; init; } = "Sharplight model feed";

    /// <summary>How long a published index stays valid (freeze protection: republish before it expires).</summary>
    public TimeSpan Validity { get; init; } = TimeSpan.FromDays(30);

    /// <summary>Package summaries per catalog page.</summary>
    public int PageSize { get; init; } = 200;

    /// <summary>
    /// Move package files from the staging folders into the feed folder instead of copying them (instant on the same volume), so a large
    /// package exists once on disk. The staging folder keeps its manifest; a failed publish leaves the file where it was.
    /// </summary>
    public bool MovePackageFiles { get; init; }

    /// <summary>
    /// Current ratings of a package (by its manifest) for the listing: each field set here wins over the manifest's own, so ratings can be
    /// added or changed by indexing again, without new package versions. <see langword="null"/> lists the manifests' ratings.
    /// </summary>
    public Func<PackageManifest, PackageRatings?>? Ratings { get; init; }

    /// <summary>
    /// The model set definitions of the feed (docs/model-feed.md "Model sets"), resolved against the channel's packages at each indexing
    /// (<see cref="Sets.FeedSetListing.Resolve(IEnumerable{Sets.FeedModelSet}, IEnumerable{Index.FeedPackageSummary})"/>) into <c>catalog/sets.json</c>, in this order. <see langword="null"/> keeps the sets of
    /// the channel's previous listing (re-resolved against the new packages); an empty list publishes no sets.
    /// </summary>
    public IReadOnlyList<Sets.FeedModelSet>? Sets { get; init; }

    /// <summary>Called with each set or optional set component that is left out because the channel does not list its package.</summary>
    public Action<string>? SetProblem { get; init; }
}
