using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Services.Platform;

namespace Sharplight.Studio.ViewModels;

/// <summary>The About dialog: name, version (from the build's version number), license and links.</summary>
internal sealed partial class AboutViewModel : ObservableObject
{
    /// <summary>The application's name, as the menus and the window show it.</summary>
    public const string ApplicationName = "Sharplight Studio";

    /// <summary>The repository.</summary>
    public const string RepositoryUrl = "https://github.com/infernitytech/sharplight";

    private readonly IPlatformServices _platform;
    private readonly Func<Task>? _showCredits;

    /// <param name="platform">Opens the links.</param>
    /// <param name="version">The version the app runs (the update service's current version).</param>
    /// <param name="showCredits">Shows the third-party credits (Settings, Data and about); null hides the button.</param>
    public AboutViewModel(IPlatformServices platform, string version, Func<Task>? showCredits = null)
    {
        _platform = platform;
        Version = version;
        _showCredits = showCredits;
    }

    /// <summary>The application's name.</summary>
    public string Name => ApplicationName;

    /// <summary>The version.</summary>
    public string Version { get; }

    /// <summary>One line about what the app is.</summary>
    public string Description => "Find, download, convert, run and serve local AI models, on the Sharplight inference engine for .NET.";

    /// <summary>The license.</summary>
    public string License => "MIT License.";

    /// <summary>The copyright line.</summary>
    public string Copyright => "Copyright (c) Sharplight contributors.";

    /// <summary>The repository.</summary>
    public string Repository => RepositoryUrl;

    /// <summary>The third-party credits can be shown.</summary>
    public bool HasCredits => _showCredits is not null;

    /// <summary>The dialog is shown.</summary>
    [ObservableProperty]
    public partial bool IsOpen { get; set; }

    /// <summary>Opens a link in the browser.</summary>
    [RelayCommand]
    private void OpenLink(string? url)
    {
        if (!string.IsNullOrEmpty(url))
        {
            _platform.Open(url);
        }
    }

    /// <summary>Closes the dialog and shows the third-party credits.</summary>
    [RelayCommand]
    private Task ShowCreditsAsync()
    {
        IsOpen = false;
        return _showCredits?.Invoke() ?? Task.CompletedTask;
    }

    /// <summary>Closes the dialog.</summary>
    [RelayCommand]
    private void Close() => IsOpen = false;
}
