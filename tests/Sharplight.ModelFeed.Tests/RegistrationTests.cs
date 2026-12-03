using Microsoft.Extensions.DependencyInjection;
using Sharplight.ModelFeed.Client;
using Sharplight.ModelFeed.Index;
using Sharplight.ModelFeed.Publishing;
using Sharplight.ModelFeed.Resolution;

namespace Sharplight.ModelFeed.Tests;

/// <summary><c>AddModelFeed</c> / <c>AddModelFeedClient</c>, the public <see cref="FeedJson"/> entry points and <see cref="FeedTransports"/> (#1095).</summary>
public sealed class RegistrationTests
{
    [Fact]
    public void AddModelFeed_RegistersTheReadingServices_NotThePublisher()
    {
        using var provider = new ServiceCollection().AddModelFeed().AddModelFeed().BuildServiceProvider();
        Assert.NotNull(provider.GetService<DependencyResolver>());
        Assert.NotNull(provider.GetService<PackageDownloader>());
        Assert.IsType<MemoryFeedStateStore>(provider.GetService<IFeedStateStore>());
        Assert.Null(provider.GetService<FeedPublisher>());
        Assert.Null(provider.GetService<FeedClient>());
    }

    [Fact]
    public async Task AddModelFeedClient_ReadsTheConfiguredFeed_WithTheRegisteredStateAndClock()
    {
        using var feed = new TestFeed();
        await feed.PublishAsync(await feed.StageAsync("alpha.q8", "1.0.0"));
        var state = new MemoryFeedStateStore();
        var services = new ServiceCollection();
        services.AddSingleton<TimeProvider>(feed.Time);
        services.AddSingleton<IFeedStateStore>(state);
        services.AddModelFeedClient(options =>
        {
            options.Location = feed.Folder;
            options.TrustedRoots = [feed.RootKey.PublicKey];
        });
        using var provider = services.BuildServiceProvider();

        var client = provider.GetRequiredService<FeedClient>();
        Assert.Same(client, provider.GetRequiredService<FeedClient>());
        var snapshot = await client.GetSnapshotAsync(TestContext.Current.CancellationToken);
        Assert.True(snapshot.Verified);
        Assert.Equal(["alpha.q8"], snapshot.Packages.Select(package => package.Id));
        Assert.Equal(1, (await state.GetAsync(client.StateKey, TestContext.Current.CancellationToken))?.Sequence);
    }

    [Fact]
    public void AddModelFeedClient_WithoutLocation_FailsWhenResolved()
    {
        using var provider = new ServiceCollection().AddModelFeedClient(options => options.RequireSignature = false).BuildServiceProvider();
        Assert.Throws<InvalidOperationException>(() => provider.GetRequiredService<FeedClient>());
    }

    [Fact]
    public void FeedJson_RoundTripsFeedDocuments_AndRejectsOtherTypes()
    {
        var summary = new FeedPackageSummary { Id = "alpha.q8", LatestVersion = "1.0.0", Versions = ["1.0.0"], ManifestDigest = "sha256:01", IndexDigest = "sha256:00" };
        var bytes = FeedJson.Write(summary);
        Assert.Equal((byte)'\n', bytes[^1]);
        var read = FeedJson.Read<FeedPackageSummary>(bytes, "The summary");
        Assert.Equal(summary.Id, read.Id);
        Assert.Equal(summary.Versions, read.Versions);
        Assert.Throws<FeedFormatException>(() => FeedJson.Read<FeedPackageSummary>("{"u8, "The summary"));
        Assert.Throws<NotSupportedException>(() => FeedJson.Write(new Uri("https://example.com")));
    }

    [Fact]
    public void FeedTransports_Create_NeedsAnHttpClientOnlyForHttpFeeds()
    {
        var folder = Path.Combine(Path.GetTempPath(), "feed-transport");
        Assert.StartsWith("file://", FeedTransports.Create(folder).Location, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => FeedTransports.Create("https://feed.test/models/v1"));
        using var http = new HttpClient();
        Assert.Equal("https://feed.test/models/v1/", FeedTransports.Create("https://feed.test/models/v1", http).Location);
    }
}
