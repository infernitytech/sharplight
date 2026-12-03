using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Inspection;
using Sharplight.Studio.Services.Precompile;

namespace Sharplight.Studio.ViewModels.Inspector;

/// <summary>
/// The artifacts tab: the precompilation stages stored per provider (portable code per device profile, device code per device and
/// driver), every stored artifact set ordered by provider and stage, and the selected one. *Check on this machine* compares the sets with
/// this machine's devices (used, stale with the differing keys, for another device) and *Prune stale sets* removes the stale ones.
/// </summary>
internal sealed partial class ArtifactsViewModel : ObservableObject
{
    /// <param name="sets">The stored sets in section-table order.</param>
    /// <param name="layout">The package's file layout, for the section of each set; null leaves it out.</param>
    public ArtifactsViewModel(IReadOnlyList<ArtifactSetInfo> sets, PackageLayout? layout = null)
    {
        Sets = [.. sets.Select(s => new ArtifactSetViewModel(s, layout?.ArtifactSet(s.Id)))
            .OrderBy(s => s.Provider, StringComparer.Ordinal).ThenBy(s => s.StageOrder).ThenBy(s => s.Id, StringComparer.Ordinal)];
        Stages = [.. Sets.Select(s => new ArtifactStageRow(s.Provider, s.Stage, s.BuiltFor, s.Label))];
        Summary = Sets.Count == 0
            ? "No precompiled artifacts: kernels are compiled when the model is loaded."
            : $"{ByteFormat.Count(Sets.Count, "artifact set", "artifact sets")} for {ByteFormat.Count(Sets.Select(s => s.Provider).Distinct().Count(), "provider", "providers")}, "
                + $"{ByteFormat.Count(Sets.Sum(s => s.EntryCount), "entry", "entries")}, {ByteFormat.Format(Sets.Sum(s => s.TotalBytes))}";
        SelectedSet = Sets.FirstOrDefault();
    }

    /// <summary>Every set, by provider, stage (portable code before device code) and id.</summary>
    public IReadOnlyList<ArtifactSetViewModel> Sets { get; }

    /// <summary>The stages per provider and target, in the order of <see cref="Sets"/>.</summary>
    public IReadOnlyList<ArtifactStageRow> Stages { get; }

    /// <summary>True when the package holds no artifacts.</summary>
    public bool IsEmpty => Sets.Count == 0;

    /// <summary>Totals.</summary>
    public string Summary { get; }

    /// <summary>The set shown on the right.</summary>
    [ObservableProperty]
    public partial ArtifactSetViewModel? SelectedSet { get; set; }

    /// <summary>What the tab can do on this machine (check, prune); null when opened without them (nothing to check against).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanCheck))]
    [NotifyCanExecuteChangedFor(nameof(CheckDevicesCommand))]
    public partial PackageArtifactActions? Actions { get; set; }

    /// <summary>True while the devices are checked.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanCheck), nameof(CanPrune))]
    [NotifyCanExecuteChangedFor(nameof(CheckDevicesCommand), nameof(PruneStaleCommand))]
    public partial bool IsChecking { get; private set; }

    /// <summary>True while stale sets are removed.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanCheck), nameof(CanPrune))]
    [NotifyCanExecuteChangedFor(nameof(CheckDevicesCommand), nameof(PruneStaleCommand))]
    public partial bool IsPruning { get; private set; }

    /// <summary>Whether a check has completed (the rows below are filled).</summary>
    [ObservableProperty]
    public partial bool HasChecked { get; private set; }

    /// <summary>The checked devices.</summary>
    [ObservableProperty]
    public partial IReadOnlyList<ArtifactDeviceRow> Devices { get; private set; } = [];

    /// <summary>Ids of the sets that are stale on a checked device and used by none.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStaleSets), nameof(CanPrune), nameof(PruneLabel))]
    [NotifyCanExecuteChangedFor(nameof(PruneStaleCommand))]
    public partial IReadOnlySet<string> StaleSets { get; private set; } = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>Outcome of the check or prune, or the error.</summary>
    [ObservableProperty]
    public partial string? CheckStatus { get; set; }

    /// <summary>Rewrite the file without the removed bytes after a prune (else they stay as dead space until a compact).</summary>
    [ObservableProperty]
    public partial bool CompactAfterPrune { get; set; } = true;

    /// <summary>Whether a check can start.</summary>
    public bool CanCheck => Actions is not null && !IsChecking && !IsPruning;

    /// <summary>Whether a check found stale sets.</summary>
    public bool HasStaleSets => StaleSets.Count > 0;

    /// <summary>Whether a prune can start.</summary>
    public bool CanPrune => Actions is not null && HasStaleSets && !IsChecking && !IsPruning;

    /// <summary>Text of the prune button.</summary>
    public string PruneLabel => $"Prune {ByteFormat.Count(StaleSets.Count, "stale set", "stale sets")}";

    /// <summary>Checks the package's sets against this machine's devices and shows the result per device and per set.</summary>
    [RelayCommand(CanExecute = nameof(CanCheck))]
    public async Task CheckDevicesAsync()
    {
        if (Actions is not { } actions)
        {
            return;
        }

        IsChecking = true;
        CheckStatus = "Checking the stored sets against this machine's devices…";
        try
        {
            ApplyCheck(await actions.Check(CancellationToken.None));
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException or NotSupportedException
            or InvalidOperationException)
        {
            CheckStatus = $"Cannot check: {error.Message}";
        }
        finally
        {
            IsChecking = false;
        }
    }

    /// <summary>Shows a check's result: per device a summary and its targets' outlook, per set its status on each device.</summary>
    /// <param name="check">The check.</param>
    public void ApplyCheck(PackageArtifactCheck check)
    {
        ArgumentNullException.ThrowIfNull(check);
        var stale = check.StaleSets;
        foreach (var set in Sets)
        {
            set.ApplyCheck(check.Reports, stale);
        }

        Devices = [.. check.Reports.Select(DeviceRow)];
        StaleSets = stale;
        HasChecked = true;
        var status = check.Reports.Count == 0
            ? "No device on this machine keeps precompiled artifacts (only the CPU, or no GPU provider is available)."
            : stale.Count == 0
                ? $"No stale sets on {ByteFormat.Count(check.Reports.Count, "device", "devices")}."
                : $"{ByteFormat.Count(stale.Count, "set is", "sets are")} stale on this machine and used by none of its devices.";
        if (check.Skipped.Count > 0)
        {
            status += " Not checked: " + string.Join("; ", check.Skipped);
        }

        CheckStatus = status;
    }

    /// <summary>Removes the stale sets from the package (and compacts it when <see cref="CompactAfterPrune"/>); the inspector reads it again.</summary>
    [RelayCommand(CanExecute = nameof(CanPrune))]
    public async Task PruneStaleAsync()
    {
        if (Actions is not { } actions || StaleSets.Count == 0)
        {
            return;
        }

        IsPruning = true;
        CheckStatus = $"Removing {ByteFormat.Count(StaleSets.Count, "stale set", "stale sets")}…";
        try
        {
            CheckStatus = await actions.Prune(StaleSets, CompactAfterPrune, CancellationToken.None);
        }
        catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException or InvalidOperationException)
        {
            CheckStatus = $"Not pruned: {error.Message}";
            return;
        }
        finally
        {
            IsPruning = false;
        }

        // The package changed: the inspector reads it again and checks the new sets (this view model is replaced).
        await actions.Changed();
    }

    private ArtifactDeviceRow DeviceRow(ArtifactCompatibilityReport report)
    {
        var model = report.Sets.Where(s => s.Source == ArtifactSetSource.Model).ToList();
        int used = model.Count(s => s.Status == ArtifactSetStatus.Usable);
        int stale = model.Count(s => s.Status == ArtifactSetStatus.Stale);
        var parts = new List<string> { $"uses {used} of {ByteFormat.Count(Sets.Count, "set", "sets")}" };
        if (stale > 0)
        {
            parts.Add($"{stale} stale");
        }

        if (report.CompilesKernels)
        {
            parts.Add("compiles kernels at load");
        }

        if (report.CompilesDeviceCode)
        {
            parts.Add("the driver compiles device code at load");
        }

        if (!report.CompilesKernels && !report.CompilesDeviceCode)
        {
            parts.Add("loads from stored code");
        }

        return new ArtifactDeviceRow(report.Device.Name, report.Device.Provider, string.Join(" · ", parts),
            string.Join(Environment.NewLine, report.Targets.Select(t => t.Description)), stale > 0);
    }

    /// <summary>Selects the set with the id <paramref name="id"/> (the name of its ARTS section).</summary>
    public void Select(string id)
    {
        if (Sets.FirstOrDefault(s => s.Id == id) is { } set)
        {
            SelectedSet = set;
        }
    }
}
