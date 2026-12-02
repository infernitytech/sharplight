using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Studio.Services.Inspection;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Precompile;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inspector;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.Tests;

/// <summary>The inspector's artifacts tab on this machine (#686): per device status of each set, stale sets highlighted, prune.</summary>
public sealed class InspectorArtifactCheckTests
{
    private static readonly DeviceInfo s_gpu = new() { Provider = "vulkan", Index = 0, Name = "Test GPU", Kind = DeviceKind.DiscreteGpu };

    [Fact]
    public async Task Check_marks_the_stale_set_and_prune_removes_it_then_checks_again()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "small", DisplayName = "small.slm", Path = path, Format = "SLM" });
        // The device uses the code set; the binary set was built for it under another driver.
        services.Precompiler.ArtifactCheck = p => Check(ModelPackageReader.Open(p).ArtifactSets);
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        await library.ShowArtifactsAsync(library.Entries.Single());
        var inspector = Assert.IsType<PackageInspectorViewModel>(library.Inspector);
        var artifacts = inspector.Package!.Artifacts;
        Assert.True(artifacts.CanCheck);
        Assert.False(artifacts.HasChecked);

        await artifacts.CheckDevicesCommand.ExecuteAsync(null);

        Assert.True(artifacts.HasChecked);
        var code = artifacts.Sets.Single(s => s.Tier == ArtifactTiers.Code);
        var binary = artifacts.Sets.Single(s => s.Tier == ArtifactTiers.Binary);
        Assert.False(code.IsStale);
        Assert.Equal("Used by Test GPU", code.MachineStatus);
        Assert.True(binary.IsStale);
        Assert.Equal("Stale on Test GPU", binary.MachineStatus);
        var row = Assert.Single(binary.DeviceStatuses);
        Assert.True(row.IsStale);
        Assert.Contains("driver", row.Detail, StringComparison.Ordinal);
        var device = Assert.Single(artifacts.Devices);
        Assert.True(device.HasStale);
        Assert.Contains("uses 1 of 2 sets", device.Summary, StringComparison.Ordinal);
        Assert.Equal([binary.Id], artifacts.StaleSets);
        Assert.True(artifacts.CanPrune);
        Assert.Equal("Prune 1 stale set", artifacts.PruneLabel);

        await artifacts.PruneStaleCommand.ExecuteAsync(null);

        var prune = Assert.Single(services.Precompiler.Prunes);
        Assert.Equal((path, true), (prune.Path, prune.Compact));
        // The inspector read the package again, stayed on the tab and checked the remaining set.
        Assert.Same(inspector, library.Inspector);
        Assert.Equal((int)InspectorTab.Artifacts, inspector.SelectedTab);
        var after = inspector.Package!.Artifacts;
        Assert.NotSame(artifacts, after);
        Assert.Equal([ArtifactTiers.Code], after.Sets.Select(s => s.Tier));
        Assert.True(after.HasChecked);
        Assert.False(after.HasStaleSets);
        Assert.StartsWith("Removed 1 stale artifact set; the file shrank by", after.CheckStatus, StringComparison.Ordinal);
        Assert.Single(ModelPackageReader.Open(path).ArtifactSets);
    }

    [Fact]
    public async Task Prune_is_refused_while_the_model_is_resident()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "small", DisplayName = "small.slm", Path = path, Format = "SLM" });
        services.Precompiler.ArtifactCheck = p => Check(ModelPackageReader.Open(p).ArtifactSets);
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        var entry = library.Entries.Single();
        await library.ShowArtifactsAsync(entry);
        var artifacts = library.Inspector!.Package!.Artifacts;
        await artifacts.CheckDevicesCommand.ExecuteAsync(null);
        entry.IsLoaded = true;

        await artifacts.PruneStaleCommand.ExecuteAsync(null);

        Assert.Empty(services.Precompiler.Prunes);
        Assert.StartsWith("Not pruned: Unload the model first", artifacts.CheckStatus, StringComparison.Ordinal);
        Assert.Equal(2, ModelPackageReader.Open(path).ArtifactSets.Count);
    }

    [Fact]
    public async Task Without_devices_nothing_is_stale_and_an_inspector_without_actions_cannot_check()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        var inspector = new PackageInspectorViewModel(path, null, () => { });
        Assert.True(await inspector.LoadAsync(), inspector.Error);
        var artifacts = inspector.Package!.Artifacts;
        Assert.False(artifacts.CanCheck);

        artifacts.ApplyCheck(new PackageArtifactCheck([], ["cuda: driver too old"]));

        Assert.False(artifacts.HasStaleSets);
        Assert.Empty(artifacts.Devices);
        Assert.All(artifacts.Sets, s => Assert.Null(s.MachineStatus));
        Assert.Contains("Not checked: cuda: driver too old", artifacts.CheckStatus, StringComparison.Ordinal);
    }

    /// <summary>A report of the test GPU: code sets usable, binary sets stale (driver 1.0 stored, 2.0 on the device).</summary>
    internal static PackageArtifactCheck Check(IReadOnlyList<ArtifactSetInfo> sets)
    {
        var rows = sets.Select(set => set.Tier == ArtifactTiers.Binary
            ? new ArtifactSetCompatibility(ArtifactSetSource.Model, set.Id, set.Descriptor, ArtifactSetStatus.Stale, null,
                [new ArtifactKeyMismatch(ArtifactDescriptorKeys.Driver, ArtifactMismatchReason.Driver, "1.0", "2.0")])
            : new ArtifactSetCompatibility(ArtifactSetSource.Model, set.Id, set.Descriptor, ArtifactSetStatus.Usable, null, [])).ToList();
        return new PackageArtifactCheck([new ArtifactCompatibilityReport(s_gpu, rows, [])], []);
    }
}
