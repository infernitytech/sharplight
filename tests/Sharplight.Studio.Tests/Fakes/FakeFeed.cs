using Sharplight.ModelFeed.Resolution;
using Sharplight.Studio.Services.Feed;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A feed that lists nothing, for tests that do not use it.</summary>
internal sealed class FakeFeed : IFeedService
{
    /// <summary>Whether the feed is offered; on, so tests see the feed's pages (the app's default is off for now, #2603).</summary>
    public bool Enabled { get; init; } = true;

    public string Url => FeedOptions.DefaultUrl;

    public string Channel => FeedOptions.Stable;

    public CompatibilityEnvironment Environment { get; } = new();

    /// <summary>How often the listing was read.</summary>
    public int Listings { get; private set; }

    public Task<FeedListing> GetListingAsync(CancellationToken cancellationToken)
    {
        Listings++;
        return Task.FromResult(new FeedListing { Verified = true });
    }

    public Task<FeedInstallResult> InstallAsync(string id, IProgress<FeedInstallProgress>? progress, CancellationToken cancellationToken)
        => throw new InvalidOperationException("The fake feed installs nothing.");
}
