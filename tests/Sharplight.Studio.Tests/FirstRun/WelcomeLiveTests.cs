using Sharplight.Models;
using Sharplight.Studio.Models;
using Sharplight.Hosting.Recommendation;
using Sharplight.Studio.Services.Feed;
using Sharplight.Studio.Services.FirstRun;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Welcome;

namespace Sharplight.Studio.Tests.FirstRun;

/// <summary>
/// The welcome flow against the published feed (https://download.sharplight.dev/models): detects the machine, recommends from the real catalog,
/// installs the smallest listed chat model with the embedded root key, loads it through the engine and opens a chat. Skipped without network access.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class WelcomeLiveTests
{
    /// <summary>
    /// Starter preferences that keep the smoke test small whatever the catalog grows to: one chat model, no speech and no embeddings, and a
    /// download cap of the smallest listed chat package's size, so the recommender (which picks the largest model that fits) has exactly that
    /// package to choose (#1838: with a fixed 3 GiB cap it picked Ministral 3 3B once the feed listed Qwen3 0.6B / 1.7B). CI runners have no GPU,
    /// so the CPU budget is raised above the built-in 3 GiB cap in case the smallest chat model ever needs more (#1456).
    /// </summary>
    /// <param name="maxDownloadMiB">The chat role's download cap.</param>
    private static string Preferences(long maxDownloadMiB) => $$"""
        {
          "cpuMaxMiB": 8192,
          "cpuMemoryFraction": 0.6,
          "roles": [ { "role": "Chat", "kind": "text-generation", "task": "chat", "preselected": true, "maxDownloadMiB": {{maxDownloadMiB}}, "prefer": [] } ]
        }
        """;

    private static async Task<bool> ReachableAsync()
    {
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(8) };
            using var response = await http.GetAsync(FeedOptions.DefaultUrl + "/stable/index.json", TestContext.Current.CancellationToken);
            return response.IsSuccessStatusCode;
        }
        catch (Exception error) when (error is HttpRequestException or TaskCanceledException)
        {
            return false;
        }
    }

    [Fact]
    public async Task OfficialFeed_SmallestChatModel_InstallsLoadsAndOpensAChat()
    {
        Assert.SkipUnless(await ReachableAsync(), "download.sharplight.dev is not reachable");
        var ct = TestContext.Current.CancellationToken;
        using var fakes = new TestServices();
        using var feed = new FeedService(fakes.Settings, new FeedOptions
        {
            Enabled = true,
            TrustedRoots = [FeedOptions.OfficialRootKey()],
            StateFile = Path.Combine(fakes.Directory, "feed-state.json"),
            CacheDirectory = Path.Combine(fakes.Directory, "feed-cache"),
        });
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        Assert.SkipWhen(runtime.Devices.Count == 0, "no compute device");
        var services = fakes.Services with { Feed = feed, Runtime = runtime, Library = new ModelLibrary(fakes.Settings, TestHost.Packages) };
        string preferences = services.StorageLocation.Paths.StarterModelsFile;
        Directory.CreateDirectory(Path.GetDirectoryName(preferences)!);
        var listing = await feed.GetListingAsync(ct);
        Assert.Null(listing.Failure);
        long smallestChat = listing.Packages
            .Where(package => package.Model?.Kind == ModelKinds.TextGeneration && StarterRecommender.ToCandidate(package, feed.Environment).CanRecommend)
            .Min(package => package.Size);
        await File.WriteAllTextAsync(preferences, Preferences((smallestChat + (1L << 20) - 1) >> 20), ct);
        var navigator = new FakeNavigator();
        var models = new ModelsPageViewModel(services, navigator);
        var welcome = new WelcomePageViewModel(services, navigator, models);

        await welcome.ActivateAsync();
        await welcome.Loading.WaitAsync(TimeSpan.FromMinutes(2), ct);

        Assert.Null(models.Discover.Feed.Failure);
        var chat = Assert.Single(welcome.Items);
        var smallest = models.Discover.Feed.AllPackages.Where(package => package.Kind == ModelKinds.TextGeneration && package.IsInstallable)
            .MinBy(package => package.Summary.Size);
        Assert.Equal(smallest?.Id, chat.Package.Id);
        await welcome.GetStartedAsync().WaitAsync(TimeSpan.FromMinutes(10), ct);

        Assert.Null(welcome.Error);
        var model = Assert.Single(runtime.LoadedModels);
        Assert.Equal(ModelKinds.TextGeneration, model.Kind);
        Assert.Equal(model.Id, navigator.LastChatModel?.Id);
        Assert.False(string.IsNullOrWhiteSpace(Assert.Single(navigator.SuggestedPrompts)));
        Assert.True(fakes.Settings.Current.FirstRunDone);
        await runtime.UnloadAsync(model.Id);
    }

    [Theory]
    [InlineData(8)]
    [InlineData(24)]
    public async Task OfficialFeed_BuiltInStarterModels_OfferAListedChatModel_ForAGpu(long vramGib)
    {
        Assert.SkipUnless(await ReachableAsync(), "download.sharplight.dev is not reachable");
        var ct = TestContext.Current.CancellationToken;
        using var fakes = new TestServices();
        using var feed = new FeedService(fakes.Settings, new FeedOptions
        {
            Enabled = true,
            TrustedRoots = [FeedOptions.OfficialRootKey()],
            StateFile = Path.Combine(fakes.Directory, "feed-state.json"),
            CacheDirectory = Path.Combine(fakes.Directory, "feed-cache"),
        });
        var listing = await feed.GetListingAsync(ct);
        Assert.Null(listing.Failure);
        const long gib = 1L << 30;
        var machine = new MachineProfile("Test GPU", vramGib * gib, "vulkan:0", 1, 32 * gib, 500 * gib);

        // What a fresh Studio offers on its first start with the built-in preferences: a chat model the feed still lists (#1456), never an
        // unlisted package of an earlier feed, which no unpinned install can resolve.
        var recommendation = new StarterRecommender(StarterPreferencesLoader.Load(null)).Recommend(listing.Packages, machine, feed.Environment);

        Assert.Equal(StarterOutcome.Recommended, recommendation.Outcome);
        var chat = recommendation.Items.Single(item => item.Role == StarterRole.Chat);
        Assert.NotEqual(false, chat.Package.State?.Listed);
        Assert.All(recommendation.Items, item => Assert.NotEqual(false, item.Package.State?.Listed));
    }

    [Theory]
    [InlineData(16, 12.0, "qwen3-1.7b.q8-0")]
    [InlineData(8, 5.0, "qwen3-0.6b.q8-0")]
    public async Task OfficialFeed_BuiltInStarterModels_OfferAListedQwen3_WithoutAGpu(long ramGib, double freeGib, string expected)
    {
        Assert.SkipUnless(await ReachableAsync(), "download.sharplight.dev is not reachable");
        var ct = TestContext.Current.CancellationToken;
        using var fakes = new TestServices();
        using var feed = new FeedService(fakes.Settings, new FeedOptions
        {
            Enabled = true,
            TrustedRoots = [FeedOptions.OfficialRootKey()],
            StateFile = Path.Combine(fakes.Directory, "feed-state.json"),
            CacheDirectory = Path.Combine(fakes.Directory, "feed-cache"),
        });
        var listing = await feed.GetListingAsync(ct);
        Assert.Null(listing.Failure);
        const long gib = 1L << 30;
        var machine = new MachineProfile(null, 0, null, 0, ramGib * gib, 500 * gib, SystemFreeBytes: (long)(freeGib * gib));

        // #1459: a fresh Studio without a usable GPU gets the largest listed Qwen3 under min(3 GiB, 40 % of the free memory)
        // (docs/benchmarks/1459.md; StarterRecommenderTests.WithoutAGpu_TheBuiltInPreferences_OfferAFeedQwen3 with the manifests' figures).
        var recommendation = new StarterRecommender(StarterPreferencesLoader.Load(null)).Recommend(listing.Packages, machine, feed.Environment);

        Assert.Equal(StarterOutcome.Recommended, recommendation.Outcome);
        var chat = recommendation.Items.Single(item => item.Role == StarterRole.Chat);
        Assert.Equal(expected, chat.Package.Id);
        Assert.NotEqual(false, chat.Package.State?.Listed);
        Assert.All(recommendation.Items, item => Assert.NotEqual(false, item.Package.State?.Listed));
    }
}
