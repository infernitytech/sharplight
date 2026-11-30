using Microsoft.Extensions.Logging.Abstractions;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Settings;
using Sharplight.Studio.ViewModels.Settings;

namespace Sharplight.Studio.Tests;

/// <summary>The engine feature toggles of the settings: edited as rows, kept in the settings file, set at startup.</summary>
public sealed class EngineTogglesTests
{
    [Fact]
    public Task RowsAreSavedAndReadBack() => HeadlessApp.RunAsync(() =>
    {
        using var services = new TestServices();
        var page = new SettingsPageViewModel(services.Services);
        Assert.Empty(page.EngineToggles);
        page.AddEngineToggleCommand.Execute(null);
        page.EngineToggles[0].Name = " NO_DUAL ";
        page.EngineToggles[0].Value = "1";
        page.AddEngineToggleCommand.Execute(null);
        page.EngineToggles[1].Name = "not a name";
        Assert.True(page.EngineToggles[1].IsInvalid);
        Assert.Equal([new("NO_DUAL", "1")], services.Services.Settings.Current.FeatureToggles);

        // The same toggle spelled with its prefix: the last row counts.
        page.EngineToggles[1].Name = "SHARPLIGHT_NO_DUAL";
        page.EngineToggles[1].Value = "0";
        Assert.Equal([new("SHARPLIGHT_NO_DUAL", "0")], services.Services.Settings.Current.FeatureToggles);

        var reopened = new SettingsPageViewModel(services.Services);
        Assert.Equal("0", Assert.Single(reopened.EngineToggles).Value);
        reopened.EngineToggles[0].RemoveCommand.Execute(null);
        Assert.Empty(services.Services.Settings.Current.FeatureToggles);
        return Task.CompletedTask;
    });

    [Fact]
    public void StartupSetsTheValidTogglesOfTheFile()
    {
        using var dir = new TempDir();
        string name = "TEST_" + Guid.NewGuid().ToString("N").ToUpperInvariant();
        string read = name + "_READ";
        Assert.Null(FeatureToggles.Read(read));
        var path = dir.File("settings.json");
        JsonSettingsService.Save(path, new AppSettings { FeatureToggles = new Dictionary<string, string> { ["no name"] = "1", [read] = "1", [name] = "on" } });
        EngineToggles.Apply(JsonSettingsService.Load(path), NullLogger.Instance);
        Assert.Equal("on", FeatureToggles.Peek(name));
        Assert.Null(FeatureToggles.Peek(read));
        FeatureToggles.Set(name, null);
    }
}
