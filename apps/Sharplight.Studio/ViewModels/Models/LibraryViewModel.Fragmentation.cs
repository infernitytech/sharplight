using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Maintenance;
using Sharplight.Studio.ViewModels.Inspector;

namespace Sharplight.Studio.ViewModels.Models;

// Fragmented model files (#946): files written while the disk was nearly full can lie in hundreds of thousands of small pieces and then load
// several times slower than the disk allows (#932 / #938). The library checks its entries in the background, marks fragmented ones with a
// badge, shows a notice after loading one, and offers *Defragment (copy)*: a fresh copy beside the file that replaces it.
internal sealed partial class LibraryViewModel
{
    /// <summary>Checked files by path, so a refresh does not count the extents again while a file is unchanged (length, write time).</summary>
    private readonly Dictionary<string, (long Length, DateTime Written, IReadOnlyList<FileFragmentation> Result)> _fragmentationCache = new(StringComparer.Ordinal);
    private readonly Lock _fragmentationLock = new();
    private CancellationTokenSource? _fragmentationCheck;

    /// <summary>The notice after loading a model whose file is fragmented (shown on every page until dismissed), or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasLoadFragmentationNotice))]
    public partial string? LoadFragmentationNotice { get; set; }

    /// <summary>The library entry <see cref="LoadFragmentationNotice"/> is about.</summary>
    public LibraryEntryViewModel? LoadFragmentationEntry { get; private set; }

    /// <summary>A load notice about a fragmented file is shown.</summary>
    public bool HasLoadFragmentationNotice => LoadFragmentationNotice is not null;

    /// <summary>The running background check of the entries (tests wait for it).</summary>
    internal Task FragmentationCheck { get; private set; } = Task.CompletedTask;

    /// <summary>Checks <paramref name="entries"/> one after another off the UI thread and marks the fragmented ones; a newer check replaces it.</summary>
    private void StartFragmentationCheck(IReadOnlyList<LibraryEntryViewModel> entries)
    {
        if (!_services.Maintenance.CanCheckFragmentation)
        {
            return;
        }

        _fragmentationCheck?.Cancel();
        var cancellation = new CancellationTokenSource();
        _fragmentationCheck = cancellation;
        FragmentationCheck = CheckEntriesAsync(entries, cancellation.Token);
    }

    private async Task CheckEntriesAsync(IReadOnlyList<LibraryEntryViewModel> entries, CancellationToken cancellationToken)
    {
        foreach (var entry in entries)
        {
            if (cancellationToken.IsCancellationRequested)
            {
                return;
            }

            entry.Fragmented = await FindFragmentedAsync(entry, cancellationToken);
        }
    }

    /// <summary>The fragmented files of <paramref name="entry"/>, from the cache while its file is unchanged; never throws.</summary>
    private async Task<IReadOnlyList<FileFragmentation>> FindFragmentedAsync(LibraryEntryViewModel entry, CancellationToken cancellationToken, bool fresh = false)
    {
        var path = entry.Entry.Path;
        var stamp = await Task.Run(() => Stamp(path), CancellationToken.None);
        lock (_fragmentationLock)
        {
            if (!fresh && _fragmentationCache.TryGetValue(path, out var cached) && cached.Length == stamp.Length && cached.Written == stamp.Written)
            {
                return cached.Result;
            }
        }

        IReadOnlyList<FileFragmentation> result;
        try
        {
            result = await _services.Maintenance.FindFragmentedAsync(entry.Entry, cancellationToken);
        }
        catch (OperationCanceledException)
        {
            return entry.Fragmented;
        }

        lock (_fragmentationLock)
        {
            _fragmentationCache[path] = (stamp.Length, stamp.Written, result);
        }

        return result;
    }

    /// <summary>A file's length and write time (a folder's write time, length 0), to tell whether a cached check still holds.</summary>
    private static (long Length, DateTime Written) Stamp(string path)
    {
        try
        {
            var file = new FileInfo(path);
            return file.Exists ? (file.Length, file.LastWriteTimeUtc) : (0, Directory.GetLastWriteTimeUtc(path));
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return (-1, default);
        }
    }

    /// <summary>A library model was loaded: when its file is fragmented, say so where every page shows it.</summary>
    private void OnModelLoaded(LibraryEntryViewModel entry)
    {
        if (!_services.Maintenance.CanCheckFragmentation)
        {
            return;
        }

        _ = NoticeAfterLoadAsync(entry);
    }

    private async Task NoticeAfterLoadAsync(LibraryEntryViewModel entry)
    {
        var fragmented = await FindFragmentedAsync(entry, CancellationToken.None);
        entry.Fragmented = fragmented;
        if (fragmented.Count > 0 && entry.IsLoaded)
        {
            LoadFragmentationEntry = entry;
            LoadFragmentationNotice = $"{entry.Name} loaded slowly: {char.ToLowerInvariant(entry.FragmentationText[0])}{entry.FragmentationText[1..]} "
                + "Unload it, then use Defragment (copy) in the library.";
        }
    }

    [RelayCommand]
    private void DismissLoadFragmentationNotice()
    {
        LoadFragmentationNotice = null;
        LoadFragmentationEntry = null;
    }

    /// <summary>Shows the library (from the load notice), where the fragmented model has its Defragment action.</summary>
    [RelayCommand]
    private void ShowFragmentedModel()
    {
        LoadFragmentationNotice = null;
        _navigator.OpenLibrary();
    }

    /// <summary>Checks the inspected package's file off the UI thread and shows the notice in the inspector.</summary>
    private async Task ShowFragmentationInInspectorAsync(PackageInspectorViewModel inspector)
    {
        if (!_services.Maintenance.CanCheckFragmentation)
        {
            return;
        }

        var entry = Entries.FirstOrDefault(e => e.Entry.Path == inspector.Path);
        IReadOnlyList<FileFragmentation> fragmented;
        if (entry is not null)
        {
            fragmented = await FindFragmentedAsync(entry, CancellationToken.None);
            entry.Fragmented = fragmented;
        }
        else
        {
            var file = new Services.Library.LibraryEntry { Id = inspector.Path, DisplayName = Path.GetFileName(inspector.Path), Path = inspector.Path };
            fragmented = await _services.Maintenance.FindFragmentedAsync(file, CancellationToken.None);
        }

        if (fragmented.Count > 0 && ReferenceEquals(Inspector, inspector))
        {
            inspector.ShowFragmentation(LibraryEntryViewModel.DescribeFragmentation(fragmented),
                entry is null ? null : () =>
                {
                    Inspector = null;
                    return RequestDefragmentAsync(entry);
                });
        }
    }

    [RelayCommand]
    private Task DefragmentAsync(LibraryEntryViewModel entry) => RequestDefragmentAsync(entry);

    /// <summary>
    /// Asks before rewriting the fragmented files of <paramref name="entry"/> as fresh copies; a resident model is offered an unload first
    /// (its file is mapped), a model being precompiled is refused.
    /// </summary>
    public async Task RequestDefragmentAsync(LibraryEntryViewModel entry)
    {
        if (Operation.IsRunning || entry.IsDefragmenting)
        {
            return;
        }

        if (!entry.IsFragmented)
        {
            entry.Fragmented = await FindFragmentedAsync(entry, CancellationToken.None, fresh: true);
            if (!entry.IsFragmented)
            {
                Status = $"{entry.Name} is not fragmented: its files lie in large pieces on the disk.";
                return;
            }
        }

        if (WhyBlocked(entry, "defragmenting") is { } reason)
        {
            Status = reason;
            var resident = Resident([entry]);
            if (resident.Count > 0)
            {
                Ask($"{entry.Id} is loaded, and its file is mapped while it is resident. Unload it to defragment it?",
                    UnloadText(resident), destructive: false, () => UnloadThenAsync(resident, () => RequestDefragmentAsync(entry)));
            }

            return;
        }

        var files = entry.Fragmented;
        long bytes = files.Sum(file => file.FileBytes);
        var message = $"Defragment {entry.Name}? Studio copies {(files.Count == 1 ? "its file" : $"its {files.Count} fragmented files")} "
            + $"({ByteFormat.Format(bytes)}) to a new file beside {(files.Count == 1 ? "it" : "each")} and then replaces the original, so the model loads at "
            + $"the disk's speed. {ByteFormat.Format(files.Max(file => file.FileBytes))} must be free on the disk; the original stays as it is until the copy is complete.";
        Ask(message, "Defragment (copy)", destructive: false, () => DefragmentConfirmedAsync(entry, files));
    }

    private async Task DefragmentConfirmedAsync(LibraryEntryViewModel entry, IReadOnlyList<FileFragmentation> files)
    {
        IReadOnlyList<DefragmentedFile>? result = null;
        entry.IsDefragmenting = true;
        try
        {
            bool completed = await Operation.RunAsync($"Defragmenting {entry.Name}", async (progress, cancellationToken) =>
                result = await _services.Maintenance.DefragmentAsync(entry.Entry, files, progress, cancellationToken).ConfigureAwait(false));
            Status = !completed ? $"Defragmenting {entry.Name} was cancelled; the file was not changed."
                : $"Defragmented {entry.Name}: {DescribeResult(result!)}";
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Status = $"Defragmenting {entry.Name} failed: {error.Message}";
        }
        finally
        {
            entry.IsDefragmenting = false;
        }

        entry.Fragmented = await FindFragmentedAsync(entry, CancellationToken.None, fresh: true);
        if (ReferenceEquals(LoadFragmentationEntry, entry) && !entry.IsFragmented)
        {
            DismissLoadFragmentationNotice();
        }

        await ReloadAsync(entry);
    }

    /// <summary><c>~511,000 pieces → 14 pieces.</c> per file.</summary>
    private static string DescribeResult(IReadOnlyList<DefragmentedFile> files) => string.Join(" ", files.Select(file =>
        (files.Count == 1 ? "" : Path.GetFileName(file.Path) + ": ")
        + $"~{file.Before.EstimatedExtents:N0} pieces → "
        + (file.After is { } after ? $"{after.EstimatedExtents:N0} {(after.EstimatedExtents == 1 ? "piece" : "pieces")}" + (after.IsFragmented ? " (still fragmented: the disk has too little contiguous free space)" : "") : "a fresh copy")
        + "."));
}
