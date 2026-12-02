using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Monitoring;
using Sharplight.Studio.Services.Platform;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>Platform, dispatcher, theme and monitor stand-ins (UI work runs inline).</summary>
internal sealed class FakePlatform : IPlatformServices, IUiDispatcher, IThemeService, ISystemMonitor
{
    public List<string> Copied { get; } = [];

    public List<string> Opened { get; } = [];

    public Func<SystemSample>? Sampler { get; set; }

    /// <summary>What the file picker returns.</summary>
    public IReadOnlyList<string> PickedFiles { get; set; } = [];

    /// <summary>The filters of the last <see cref="PickFilesAsync"/>.</summary>
    public IReadOnlyList<FileFilter> LastFilters { get; private set; } = [];

    public Task<IReadOnlyList<string>> PickFilesAsync(string title, IReadOnlyList<FileFilter> filters, bool allowMultiple)
    {
        LastFilters = filters;
        return Task.FromResult(PickedFiles);
    }

    /// <summary>What <see cref="PickFolderAsync"/> returns (null = cancelled).</summary>
    public string? Folder { get; set; }

    public Task<string?> PickFolderAsync(string title) => Task.FromResult(Folder);

    /// <summary>What the save dialog returns (null = cancelled).</summary>
    public string? SaveTo { get; set; }

    public Task<string?> PickSaveFileAsync(string title, string suggestedName, FileFilter filter) => Task.FromResult(SaveTo);

    public Task CopyTextAsync(string text)
    {
        Copied.Add(text);
        return Task.CompletedTask;
    }

    public void Open(string pathOrUrl) => Opened.Add(pathOrUrl);

    /// <summary>The documents opened at a page or line (they also count in <see cref="Opened"/>).</summary>
    public List<(string Path, int Page, int Line)> OpenedAt { get; } = [];

    public void OpenAt(string path, int page, int line)
    {
        OpenedAt.Add((path, page, line));
        Opened.Add(path);
    }

    /// <summary>How often <see cref="Restart"/> was called.</summary>
    public int Restarts { get; private set; }

    public void Restart() => Restarts++;

    public void Post(Action action) => action();

    public void Apply(AppTheme theme, string accent)
    {
    }

    public SystemSample Sample() => Sampler?.Invoke() ?? new SystemSample(DateTimeOffset.UtcNow, 12, 1L << 30, 8L << 30, [], 0, 0, 0, 0);
}
