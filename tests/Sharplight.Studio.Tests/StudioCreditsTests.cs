using System.Text.Json;
using Avalonia.Controls;
using Avalonia.VisualTree;
using Sharplight.Studio.Models;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Settings;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>The third-party credits of Settings, Data and about (#1243): every package Studio ships is credited, and the page and the About dialog show them.</summary>
public sealed class StudioCreditsTests
{
    /// <summary>Build-time packages that ship nothing.</summary>
    private static readonly HashSet<string> s_buildOnly = new(StringComparer.OrdinalIgnoreCase) { "Nerdbank.GitVersioning", "Microsoft.NET.ILLink.Tasks" };

    [Fact]
    public void EveryPackageStudioShips_IsCredited()
    {
        // The app's own deps.json (copied next to the tests with the referenced executable) lists the packages a publish ships.
        var deps = Path.Combine(AppContext.BaseDirectory, "sharplight-studio.deps.json");
        using var document = JsonDocument.Parse(File.ReadAllText(deps));
        var packages = document.RootElement.GetProperty("libraries").EnumerateObject()
            .Where(library => library.Value.GetProperty("type").GetString() == "package")
            .Select(library => library.Name.Split('/')[0])
            .Where(name => !s_buildOnly.Contains(name))
            .ToList();
        Assert.NotEmpty(packages);

        var credited = ThirdPartyCredits.All.SelectMany(credit => credit.Packages).ToHashSet(StringComparer.OrdinalIgnoreCase);
        var uncredited = packages.Where(package => !credited.Contains(package)).ToList();
        Assert.True(uncredited.Count == 0, $"Not credited in Models/ThirdPartyCredits.cs: {string.Join(", ", uncredited)}");
    }

    [Fact]
    public void Credits_AreComplete()
    {
        Assert.All(ThirdPartyCredits.All, credit =>
        {
            Assert.False(string.IsNullOrWhiteSpace(credit.Name));
            Assert.False(string.IsNullOrWhiteSpace(credit.Usage));
            Assert.False(string.IsNullOrWhiteSpace(credit.License));
            Assert.StartsWith("https://", credit.Url, StringComparison.Ordinal);
        });
        Assert.Equal(ThirdPartyCredits.All.Count, ThirdPartyCredits.All.Select(credit => credit.Name).Distinct(StringComparer.Ordinal).Count());
    }

    [Fact]
    public Task SettingsPage_ListsTheCredits() => HeadlessApp.RunAsync(async () =>
    {
        using var services = new TestServices();
        var page = new SettingsPageViewModel(services.Services);
        page.ShowTab(SettingsTab.DataAndAbout);
        var window = new Window { Width = 1100, Height = 900, Content = new SettingsPage { DataContext = page } };
        window.Show();
        try
        {
            await HeadlessApp.RenderAsync(window);
            var list = window.GetVisualDescendants().OfType<ItemsControl>().Single(control => control.Name == "CreditsList");
            Assert.Equal(ThirdPartyCredits.All.Count, list.ItemCount);
            var texts = list.GetVisualDescendants().OfType<TextBlock>().Select(block => block.Text).ToHashSet(StringComparer.Ordinal);
            Assert.Contains("Avalonia", texts);
            Assert.Contains("LGPL-2.1-or-later", texts);

            var website = list.GetVisualDescendants().OfType<Button>().First();
            website.Command!.Execute(website.CommandParameter);
            Assert.Equal(ThirdPartyCredits.All[0].Url, services.Platform.Opened.Last());
        }
        finally
        {
            window.Close();
        }
    });

    [Fact]
    public Task AboutDialog_CreditsOpenTheSettingsTab() => HeadlessApp.RunAsync(async () =>
    {
        using var services = new TestServices();
        var viewModel = new MainWindowViewModel(services.Services);
        viewModel.ShowAbout();
        Assert.True(viewModel.About.HasCredits);

        await viewModel.About.ShowCreditsCommand.ExecuteAsync(null);

        Assert.False(viewModel.About.IsOpen);
        Assert.Same(viewModel.Settings, viewModel.CurrentPage);
        Assert.Equal(SettingsTab.DataAndAbout, viewModel.Settings.SelectedTab);
    });
}
