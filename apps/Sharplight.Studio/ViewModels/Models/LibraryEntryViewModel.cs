using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Maintenance;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A model in the library.</summary>
internal sealed partial class LibraryEntryViewModel : ObservableObject
{
    public LibraryEntryViewModel(LibraryEntry entry)
    {
        Entry = entry;
        Badges = new CapabilityBadges(entry.Capabilities);
        KindInfo = ModelKindCatalog.For(entry.Kind);
    }

    /// <summary>How the model's kind is presented (name, icon, whether the engine runs it).</summary>
    public ModelKindInfo KindInfo { get; }

    /// <summary>The kind's name (<c>Text generation</c>).</summary>
    public string KindTitle => KindInfo.Title;

    /// <summary>The kind's icon resource key.</summary>
    public string KindIcon => KindInfo.Icon;

    /// <summary>Tooltip of the kind badge: whether it is a guess and whether the engine runs it.</summary>
    public string KindToolTip => KindInfo.Id == ModelKindCatalog.Lora
        ? "LoRA adapter: choose it in the load panel of an image model"
        : KindInfo.Id == ModelKindCatalog.ControlNet
        ? "ControlNet: choose it in the load panel of an image model (or under ControlNet on the Image page)"
        : KindInfo.Runnable
        ? KindInfo.Title + (Entry.KindInferred ? " (guessed from the file type)" : "")
        : KindInfo.Title + ": Sharplight cannot run models of this kind yet" + (Entry.KindInferred ? " (guessed from the file type)" : "");

    /// <summary>The engine can load and run this kind.</summary>
    public bool IsRunnable => KindInfo.Runnable;

    /// <summary>The model; replaced when it is read again from disk (after precompiling).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Size), nameof(SizeBytes), nameof(IsPrecompiled), nameof(PrecompiledTip), nameof(LastUsedOrAdded))]
    public partial LibraryEntry Entry { get; set; }

    /// <summary>The library listing the entry, for the commands of its context menu.</summary>
    public LibraryViewModel? Library { get; init; }

    /// <summary>Id used when loading.</summary>
    public string Id => Entry.Id;

    /// <summary>Full name.</summary>
    public string Name => Entry.DisplayName;

    /// <summary><c>qwen3 · Q4_K_M · GGUF</c>.</summary>
    public string Detail => string.Join(" · ", new[] { Entry.Architecture, Entry.Quantization, Entry.Format }.Where(part => !string.IsNullOrEmpty(part)));

    /// <summary>Size on disk.</summary>
    public string Size => ByteFormat.Format(Entry.SizeBytes);

    /// <summary>Trained context, e.g. <c>40.9k ctx</c>.</summary>
    public string? Context => Entry.TrainedContextLength is { } context ? $"{ByteFormat.Count(context)} ctx" : null;

    /// <summary>When it was added.</summary>
    public string? Added => Entry.AddedAt is { } added ? RelativeTime.Format(added, DateTimeOffset.UtcNow) : null;

    /// <summary>Capability badges.</summary>
    public CapabilityBadges Badges { get; }

    /// <summary>Kernels are precompiled into the package.</summary>
    public bool IsPrecompiled => Entry.Precompiled.Count > 0;

    /// <summary>The precompiled sets, one per line, for the badge's tooltip.</summary>
    public string PrecompiledTip => "Precompiled code stored in the package (loads fast):\n" + string.Join("\n", Entry.Precompiled);

    /// <summary>The model came from the Sharplight model feed (a signed, preconverted package).</summary>
    public bool IsFromFeed => Entry.Manifest?.FeedPackage is not null;

    /// <summary>The installed feed version, e.g. <c>Feed 1.0.0</c>.</summary>
    public string FeedText => Entry.Manifest?.FeedVersion is { } version ? $"Feed {version}" : "";

    /// <summary>The feed's informal ratings of the installed package (from the listing, once it was read); empty when there are none.</summary>
    [ObservableProperty]
    public partial RatingsViewModel Ratings { get; set; } = RatingsViewModel.None;

    /// <summary>A newer version than the installed one is in the feed; null when none is known.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasFeedUpdate), nameof(FeedUpdateText), nameof(CanUpdateFromFeed))]
    public partial string? FeedUpdateVersion { get; set; }

    /// <summary>The model is being replaced by the newer version.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUpdateFromFeed))]
    public partial bool IsUpdating { get; set; }

    /// <summary>A newer feed version exists.</summary>
    public bool HasFeedUpdate => FeedUpdateVersion is not null;

    /// <summary>The badge text, e.g. <c>Update 1.1.0</c>.</summary>
    public string FeedUpdateText => FeedUpdateVersion is { } version ? $"Update {version}" : "";

    /// <summary>The update button is offered.</summary>
    public bool CanUpdateFromFeed => HasFeedUpdate && !IsUpdating;

    /// <summary>A file outside the store.</summary>
    public bool IsLocalFile => Entry.IsLocalFile;

    /// <summary>A <c>.slm</c> package file, which the package inspector can open and the precompiler update.</summary>
    public bool IsPackage => Entry.Path.EndsWith(ModelPackage.Extension, StringComparison.OrdinalIgnoreCase) && File.Exists(Entry.Path);

    /// <summary>Loaded right now (registered with the runtime, which maps the file).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanPrecompile), nameof(PrecompileHint), nameof(CanDefragment), nameof(DefragmentHint))]
    public partial bool IsLoaded { get; set; }

    /// <summary>The model's files whose bytes lie in many small pieces on the disk (#946), once checked; empty when none are.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsFragmented), nameof(FragmentationText), nameof(FragmentationTip), nameof(CanDefragment), nameof(DefragmentHint))]
    public partial IReadOnlyList<FileFragmentation> Fragmented { get; set; } = [];

    /// <summary>A file of the model is fragmented, so it loads several times slower than the disk allows.</summary>
    public bool IsFragmented => Fragmented.Count > 0;

    /// <summary>The notice of the card: what the fragmentation costs and what to do.</summary>
    public string FragmentationText => DescribeFragmentation(Fragmented);

    /// <summary>The badge's tooltip: the file(s), their pieces and the fix.</summary>
    public string FragmentationTip => Fragmented.Count == 0 ? ""
        : string.Join("\n", Fragmented.Select(file => $"{System.IO.Path.GetFileName(file.Path)}: ~{file.EstimatedExtents:N0} pieces of {file.AverageExtentBytes / 1024.0:F0} KiB on average"))
            + "\nDefragment (copy) writes a fresh copy beside the file and replaces it.";

    /// <summary>Its files are being rewritten right now.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanDefragment), nameof(DefragmentHint))]
    public partial bool IsDefragmenting { get; set; }

    /// <summary>Defragment (copy) is available: a fragmented model that is not resident, precompiled or already being copied.</summary>
    public bool CanDefragment => IsFragmented && !IsLoaded && !IsPrecompiling && !IsDefragmenting;

    /// <summary>What Defragment (copy) does, or why it is unavailable.</summary>
    public string DefragmentHint => IsDefragmenting ? "Defragmenting…"
        : IsLoaded ? "Unload the model to defragment it: its file is mapped while the model is resident."
        : IsPrecompiling ? "The model is being precompiled."
        : $"Copy the fragmented file{(Fragmented.Count == 1 ? "" : "s")} to a new file beside it ({ByteFormat.Format(Fragmented.Sum(file => file.FileBytes))} must be free) and replace the original, so the model loads at the disk's speed.";

    /// <summary><c>model.gguf lies in ~511,000 pieces of 9 KiB, so it loads several times slower than the disk allows. …</c></summary>
    public static string DescribeFragmentation(IReadOnlyList<FileFragmentation> files)
    {
        if (files.Count == 0)
        {
            return "";
        }

        var first = files[0];
        string what = files.Count == 1
            ? $"{System.IO.Path.GetFileName(first.Path)} lies in ~{first.EstimatedExtents:N0} pieces of {first.AverageExtentBytes / 1024.0:F0} KiB on the disk"
            : $"{files.Count} of its files lie in many small pieces on the disk ({System.IO.Path.GetFileName(first.Path)}: ~{first.EstimatedExtents:N0} pieces of {first.AverageExtentBytes / 1024.0:F0} KiB)";
        return $"{what}, so it loads up to a few times slower than the disk allows (files written while the disk was nearly full end up like that). "
            + (files.Any(file => file.IsVolumeNearlyFull)
                ? "The disk is nearly full now, so a copy would be fragmented too: free disk space first, then use Defragment (copy)."
                : "Defragment (copy) rewrites it as one fresh copy.");
    }


    /// <summary>Chosen in the selection mode for a bulk action.</summary>
    [ObservableProperty]
    public partial bool IsSelected { get; set; }

    /// <summary>When the model was last loaded, or null when it was not since tracking began.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(LastUsedText), nameof(LastUsedOrAdded))]
    public partial DateTimeOffset? LastUsed { get; set; }

    /// <summary>When it was last loaded; for a model never loaded, when it was added (so a new download is not "unused").</summary>
    public DateTimeOffset? LastUsedOrAdded => LastUsed ?? Entry.AddedAt;

    /// <summary><c>Used 3 days ago</c>, or <c>Never loaded</c>.</summary>
    public string LastUsedText => LastUsed is { } used ? $"Used {RelativeTime.Format(used, DateTimeOffset.UtcNow)}" : "Never loaded";

    /// <summary>The size in bytes.</summary>
    public long SizeBytes => Entry.SizeBytes;

    /// <summary>Where the bytes are, once read (the size details of the card).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasBreakdown))]
    public partial ModelSizeBreakdown? Breakdown { get; set; }

    /// <summary>The breakdown is shown.</summary>
    [ObservableProperty]
    public partial bool IsBreakdownOpen { get; set; }

    /// <summary>The breakdown is being read.</summary>
    [ObservableProperty]
    public partial bool IsLoadingBreakdown { get; set; }

    /// <summary>The breakdown was read.</summary>
    public bool HasBreakdown => Breakdown is not null;

    /// <summary>The lines of <see cref="Breakdown"/>: weights, attachments, precompiled artifacts per provider and device, the rest.</summary>
    public ObservableCollection<BreakdownLineViewModel> BreakdownLines { get; } = [];

    /// <summary>The model's package is exported with or without artifacts, imported or deleted right now.</summary>
    [ObservableProperty]
    public partial bool IsBusy { get; set; }

    /// <summary>Fills <see cref="BreakdownLines"/> from <see cref="Breakdown"/>.</summary>
    public void ShowBreakdown(ModelSizeBreakdown breakdown)
    {
        Breakdown = breakdown;
        BreakdownLines.Clear();
        if (!breakdown.IsPackage)
        {
            BreakdownLines.Add(new BreakdownLineViewModel("Files", "not a .slm package: only the total is known", breakdown.TotalBytes, breakdown.TotalBytes));
            return;
        }

        BreakdownLines.Add(new BreakdownLineViewModel("Weights", "", breakdown.WeightBytes, breakdown.TotalBytes));
        if (breakdown.AttachmentBytes > 0)
        {
            BreakdownLines.Add(new BreakdownLineViewModel("Attachments", "tokenizer, scheduler and other files", breakdown.AttachmentBytes, breakdown.TotalBytes));
        }

        foreach (var artifact in breakdown.Artifacts)
        {
            string title = artifact.Device.Length == 0 ? $"Precompiled · {artifact.Provider}" : $"Precompiled · {artifact.Provider} · {artifact.Device}";
            string detail = $"{ByteFormat.Count(artifact.Entries, "entry", "entries")}{(artifact.Description.Length == 0 ? "" : " · " + artifact.Description)}";
            BreakdownLines.Add(new BreakdownLineViewModel(title, detail, artifact.Bytes, breakdown.TotalBytes));
        }

        if (breakdown.ReclaimableBytes > 0)
        {
            BreakdownLines.Add(new BreakdownLineViewModel("Unused space", "replaced artifacts, removed by compacting", breakdown.ReclaimableBytes, breakdown.TotalBytes));
        }

        BreakdownLines.Add(new BreakdownLineViewModel("Definition and index", "graphs, weight index, padding", breakdown.OtherBytes, breakdown.TotalBytes));
    }

    /// <summary>Being precompiled right now.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanPrecompile), nameof(PrecompileHint), nameof(HasPrecompileDetails), nameof(CanDefragment), nameof(DefragmentHint))]
    public partial bool IsPrecompiling { get; set; }

    /// <summary>The last precompile's summary or error, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasPrecompileDetails))]
    public partial string? PrecompileStatus { get; set; }

    /// <summary>Progress and results per provider and device of the running or last precompile.</summary>
    public ObservableCollection<PrecompileRowViewModel> PrecompileRows { get; } = [];

    /// <summary>Show the precompile panel of the card.</summary>
    public bool HasPrecompileDetails => IsPrecompiling || PrecompileStatus is not null;

    /// <summary>
    /// The Precompile action is available: a package that is neither resident (the package is rewritten in place, so it must not be
    /// mapped by an engine) nor being precompiled.
    /// </summary>
    public bool CanPrecompile => IsPackage && !IsLoaded && !IsPrecompiling;

    /// <summary>What the Precompile action does, or why it is unavailable.</summary>
    public string PrecompileHint => IsPrecompiling ? "Precompiling…"
        : !IsPackage ? "Only .slm packages can be precompiled: convert the model first."
        : IsLoaded ? "Unload the model to precompile it: the package is rewritten in place and is in use while the model is resident."
        : "Compile the GPU code for every execution provider and device on this machine and store it in the package, so loads skip compilation.";

    /// <summary>Cancels the running precompile.</summary>
    internal CancellationTokenSource? PrecompileCancellation { get; set; }

    /// <summary>Starts showing a precompile run.</summary>
    public void BeginPrecompile()
    {
        PrecompileRows.Clear();
        PrecompileStatus = null;
        IsPrecompiling = true;
    }

    /// <summary>Applies a progress report (on the UI thread).</summary>
    public void OnPrecompileProgress(PrecompileProgress update)
    {
        if (update.Provider.Length == 0)
        {
            PrecompileStatus = update.Message;
            return;
        }

        Row(update.Provider, update.Device).Apply(update);
    }

    /// <summary>Shows the result of a finished precompile: per device, skipped providers, and a summary line.</summary>
    public void CompletePrecompile(PackagePrecompileResult report)
    {
        foreach (var device in report.Devices)
        {
            Row(device.Provider, device.Device).Complete(device);
        }

        foreach (var skipped in report.Skipped)
        {
            var row = Row(skipped.Provider, skipped.Device);
            if (skipped.Failed)
            {
                row.Fail(skipped.Reason);
            }
            else
            {
                row.Skip(skipped.Reason);
            }
        }

        PrecompileStatus = Summarize(report);
    }

    /// <summary><c>Stored 3 artifact sets (14.2 MB) for 3 devices in 41 s · failed: metal Apple M1 Pro (...) · skipped: cpu (nothing to precompile)</c>.</summary>
    public static string Summarize(PackagePrecompileResult report)
    {
        int devices = report.Devices.Count(d => d.Portable is not null || d.DeviceCode is not null);
        var stored = report.StoredSets.Count == 0
            ? $"Already up to date for {ByteFormat.Count(devices, "device", "devices")}"
            : $"Stored {ByteFormat.Count(report.StoredSets.Count, "artifact set", "artifact sets")} ({ByteFormat.Format(report.StoredBytes)}) for {ByteFormat.Count(devices, "device", "devices")}";
        var skipped = report.Devices.Where(d => d.Portable is null && d.DeviceCode is null).Select(d => $"{d.Provider} ({d.Note ?? "nothing to precompile"})")
            .Concat(report.Skipped.Where(s => !s.Failed).Select(Describe)).ToList();
        var failed = report.Skipped.Where(s => s.Failed).Select(Describe).ToList();
        var text = $"{stored} in {ByteFormat.Duration(report.Elapsed)}";
        if (failed.Count > 0)
        {
            text = $"{text} · failed: {string.Join(", ", failed)}";
        }

        return skipped.Count == 0 ? text : $"{text} · skipped: {string.Join(", ", skipped)}";

        static string Describe(SkippedProvider s) => $"{s.Provider}{(s.Device.Length == 0 ? "" : " " + s.Device)} ({s.Reason})";
    }

    private PrecompileRowViewModel Row(string provider, string device)
    {
        var row = PrecompileRows.FirstOrDefault(r => r.Provider == provider && r.Device == device);
        if (row is null)
        {
            row = new PrecompileRowViewModel(provider, device);
            PrecompileRows.Add(row);
        }

        return row;
    }
}
