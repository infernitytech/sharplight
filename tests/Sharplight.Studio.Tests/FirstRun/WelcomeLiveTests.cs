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
/// installs a small listed chat model (Qwen3 0.6B Q8_0) with the embedded root key, loads it through the engine and opens a chat. Skipped without network access.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class WelcomeLiveTests
{
    private const string Preferences = """
        {
          // Keep the smoke test small whatever the catalog grows to: a chat model under 1 GiB, no speech and no embeddings. Qwen3 0.6B Q8_0
          // (~0.6 GB download, ~1.9 GB with a 4,096-token context, #1459) is the largest listed one under the cap and fits the built-in 3 GiB
          // CPU budget of GPU-less CI runners.
          "roles": [ { "role": "Chat", "kind": "text-generation", "task": "chat", "preselected": true, "maxDownloadMiB": 1024, "prefer": ["qwen3"] } ]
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
    public async Task OfficialFeed_SmallChatModel_InstallsLoadsAndOpensAChat()
    {
        Assert.SkipUnless(await ReachableAsync(), "download.sharplight.dev is not reachable");
        var ct = TestContext.Current.CancellationToken;
        using var fakes = new TestServices();
        using var feed = new FeedService(fakes.Settings, new FeedOptions
        {
            TrustedRoots = [FeedOptions.OfficialRootKey()],
            StateFile = Path.Combine(fakes.Directory, "feed-state.json"),
            CacheDirectory = Path.Combine(fakes.Directory, "feed-cache"),
        });
        using var runtime = new EngineModelRuntime(EngineServices.From(TestHost.Services), () => new ResidencySettings());
        Assert.SkipWhen(runtime.Devices.Count == 0, "no compute device");
        var services = fakes.Services with { Feed = feed, Runtime = runtime, Library = new ModelLibrary(fakes.Settings, TestHost.Packages) };
        string preferences = services.StorageLocation.Paths.StarterModelsFile;
        Directory.CreateDirectory(Path.GetDirectoryName(preferences)!);
        await File.WriteAllTextAsync(preferences, Preferences, ct);
        var navigator = new FakeNavigator();
        var models = new ModelsPageViewModel(services, navigator);
        var welcome = new WelcomePageViewModel(services, navigator, models);

        await welcome.ActivateAsync();
        await welcome.Loading.WaitAsync(TimeSpan.FromMinutes(2), ct);

        Assert.Null(models.Discover.Feed.Failure);
        var chat = Assert.Single(welcome.Items);
        Assert.Equal("qwen3-0.6b.q8-0", chat.Package.Id);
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
