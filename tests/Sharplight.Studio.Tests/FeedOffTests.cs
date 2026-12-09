using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Settings;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The model feed is off for now (#2603): no "Sharplight feed" mode in Discover, no feed settings or update check, no welcome flow (it installs
/// feed packages: a first start and "Get a model" open Discover), and nothing is read from the feed.
/// </summary>
public sealed class FeedOffTests
{
    [Fact]
    public void TheAppsFeedIsOffUnlessTheEnvironmentTurnsItOn()
    {
        Assert.False(new Sharplight.Studio.Services.Feed.FeedOptions { TrustedRoots = [], StateFile = "s", CacheDirectory = "c" }.Enabled);
        Assert.Equal(
            Environment.GetEnvironmentVariable(Sharplight.Studio.Services.Feed.FeedOptions.EnableVariable)?.Trim() is "1" or "true" or "TRUE" or "True",
            Sharplight.Studio.Services.Feed.FeedOptions.EnabledByEnvironment());
    }

    [Fact]
    public async Task FirstStart_WithTheFeedOff_OpensDiscoverInsteadOfTheWelcomeFlow()
    {
        using var services = new TestServices();
        var feed = new FakeFeed { Enabled = false };
        var window = new MainWindowViewModel(services.Services with { Feed = feed });

        await window.StartAsync();

        Assert.Same(window.Models, window.CurrentPage);
        Assert.Equal(ModelsPageViewModel.DiscoverTab, window.Models.SelectedTab);
        Assert.False(window.Models.Discover.IsFeedAvailable);
        Assert.False(window.Models.Discover.IsFeedMode);

        window.OpenWelcome();
        Assert.NotSame(window.Welcome, window.CurrentPage);

        window.Models.Discover.ShowFeedCommand.Execute(null);
        await window.Models.Discover.Feed.RefreshAsync();
        Assert.False(window.Models.Discover.IsFeedMode);
        Assert.Equal(0, feed.Listings);
    }

    [Fact]
    public void Settings_WithTheFeedOff_HideTheFeedAndTheModelUpdateCheck()
    {
        using var services = new TestServices();

        Assert.False(new SettingsPageViewModel(services.Services with { Feed = new FakeFeed { Enabled = false } }).IsFeedAvailable);
        Assert.True(new SettingsPageViewModel(services.Services).IsFeedAvailable);
    }
}
