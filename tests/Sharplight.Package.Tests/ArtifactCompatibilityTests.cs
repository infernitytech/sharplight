using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>The public query "which stored artifact sets serve this device, which are stale and why" (#653), and pruning stale sets.</summary>
public class ArtifactCompatibilityTests
{
    private static ArtifactSet Set(IReadOnlyDictionary<string, string> descriptor, string key = "kernel/1")
    {
        var set = new ArtifactSet(descriptor);
        set.Put(key, new byte[] { 1, 2, 3 });
        return set;
    }

    [Fact]
    public void ModelSetsAreUsableStaleOrForAnotherDevice()
    {
        using var device = new FakeArtifactDevice(driver: "2");
        var sets = new[]
        {
            FakeArtifactDevice.Code(),
            FakeArtifactDevice.Binary(driver: "1"),
            FakeArtifactDevice.Binary(driver: "2", device: "uuid-other"),
            FakeArtifactDevice.Code(provider: "cuda"),
        };
        var report = ArtifactCompatibility.Check(device, sets);

        Assert.Equal(
            [ArtifactSetStatus.Usable, ArtifactSetStatus.Stale, ArtifactSetStatus.OtherDevice, ArtifactSetStatus.OtherDevice],
            report.Sets.Select(s => s.Status));
        var stale = report.Sets[1];
        Assert.Equal(ArtifactDescriptor.Id(sets[1]), stale.Id);
        var mismatch = Assert.Single(stale.Mismatches);
        Assert.Equal((ArtifactDescriptorKeys.Driver, ArtifactMismatchReason.Driver, "1", "2"), (mismatch.Key, mismatch.Reason, mismatch.Stored, mismatch.Device));
        Assert.Equal([ArtifactMismatchReason.Gpu], report.Sets[2].Reasons);
        Assert.Null(report.Sets[3].Target);

        // The code tier comes from the model; no binary matches, so the driver compiles device code.
        Assert.False(report.CompilesKernels);
        Assert.True(report.CompilesDeviceCode);
        var code = report.Targets.Single(t => t.Target.Tier == ArtifactTiers.Code);
        Assert.Equal([report.Sets[0].Id], code.ModelSets);
        Assert.Contains("kernel compiler", report.Targets.Single(t => t.Target.Tier == ArtifactTiers.Code).Description);
        Assert.Contains("nothing stored", report.Targets.Single(t => t.Target.Tier == ArtifactTiers.Binary).Description);
    }

    [Fact]
    public void CodeOfAnotherCompilerIsStale()
    {
        using var device = new FakeArtifactDevice(compiler: "slang-2");
        var report = ArtifactCompatibility.Check(device, [FakeArtifactDevice.Code(compiler: "slang-1"), FakeArtifactDevice.Code(compiler: "slang-2", subgroup: 64)]);

        Assert.Equal(ArtifactSetStatus.Stale, report.Sets[0].Status);
        Assert.Equal([ArtifactMismatchReason.Compiler], report.Sets[0].Reasons);
        // Matched on the code target only: another subgroup size is still consulted (content-addressed entries).
        Assert.Equal(ArtifactSetStatus.Usable, report.Sets[1].Status);
        Assert.True(report.CompilesDeviceCode);
        Assert.False(report.CompilesKernels);
    }

    [Fact]
    public void NoStoredSetsMeansEverythingCompiles()
    {
        using var device = new FakeArtifactDevice();
        var report = ArtifactCompatibility.Check(device, (IArtifactSetStore?)null);
        Assert.Empty(report.Sets);
        Assert.True(report.CompilesKernels);
        Assert.True(report.CompilesDeviceCode);
    }

    [Fact]
    public void StoreSetsCountOnlyWithTheExactDescriptor()
    {
        using var tmp = new TempDir();
        var store = new ArtifactStore(tmp.File("store"));
        using (var old = new FakeArtifactDevice(driver: "1"))
        {
            foreach (var target in old.ArtifactTargets)
            {
                store.EntriesFor(target).Put(target.Tier == ArtifactTiers.Code ? "kernel/1" : FakeArtifactDevice.BinaryKey, new byte[] { 1 });
            }
        }

        using var device = new FakeArtifactDevice(driver: "2", store: store);
        var report = ArtifactCompatibility.Check(device, (IArtifactSetStore?)null);

        var code = report.Sets.Single(s => s.Tier == ArtifactTiers.Code);
        var binary = report.Sets.Single(s => s.Tier == ArtifactTiers.Binary);
        Assert.Equal((ArtifactSetSource.Store, ArtifactSetStatus.Usable), (code.Source, code.Status));
        Assert.Equal((ArtifactSetSource.Store, ArtifactSetStatus.Stale), (binary.Source, binary.Status));
        Assert.Equal([ArtifactMismatchReason.Driver], binary.Reasons);
        Assert.False(report.CompilesKernels);
        Assert.True(report.CompilesDeviceCode);
        Assert.True(report.Targets.Single(t => t.Target.Tier == ArtifactTiers.Code).InStore);
        Assert.Empty(ArtifactCompatibility.Check(device, (IArtifactSetStore?)null, includeStore: false).Sets);
    }

    [Fact]
    public void PruneDropsSetsStaleOnTheDevicesCheckedAndKeepsTheRest()
    {
        using var tmp = new TempDir();
        var p = tmp.File("p.slm");
        ModelPackage.Save(p, PackageTests.SmallDefinition(), [
            Set(FakeArtifactDevice.Code()),
            Set(FakeArtifactDevice.Binary(driver: "1"), FakeArtifactDevice.BinaryKey),
            Set(FakeArtifactDevice.Binary(driver: "2"), FakeArtifactDevice.BinaryKey),
            Set(FakeArtifactDevice.Binary(driver: "1", device: "uuid-other"), FakeArtifactDevice.BinaryKey),
            Set(FakeArtifactDevice.Code(provider: "cuda")),
        ], cancellationToken: TestContext.Current.CancellationToken);

        using var device = new FakeArtifactDevice(driver: "2");
        var report = ModelPackage.CheckArtifacts(p, device, includeStore: false);
        Assert.Equal(5, report.Sets.Count);
        var stale = ArtifactCompatibility.StaleModelSets([report]);
        Assert.Equal([ArtifactDescriptor.Id(FakeArtifactDevice.Binary(driver: "1"))], stale);

        // A set stale for one device but usable for another one checked is kept.
        using var older = new FakeArtifactDevice(driver: "1");
        Assert.Empty(ArtifactCompatibility.StaleModelSets([report, ModelPackage.CheckArtifacts(p, older, includeStore: false)]));

        Assert.Equal(1, TestHost.Packages.RemoveArtifactSets(p, (id, _) => stale.Contains(id), cancellationToken: TestContext.Current.CancellationToken));
        var after = ModelPackage.CheckArtifacts(p, device, includeStore: false);
        Assert.Equal(4, after.Sets.Count);
        Assert.DoesNotContain(after.Sets, s => s.Status == ArtifactSetStatus.Stale);
        Assert.False(after.CompilesDeviceCode);
        Assert.True(ModelPackage.Inspect(p).ReclaimableBytes > 0);
    }

    [Fact]
    public void RecorderTimesStagesAndForwardsReports()
    {
        var forwarded = new List<LoadProgress>();
        var recorder = new LoadStatisticsRecorder(new SyncProgress<LoadProgress>(forwarded.Add));
        var counter = new LoadProgressCounter(recorder, LoadStage.Compiling, 2, "gpu");
        Thread.Sleep(30);
        counter.Add(2);
        new LoadProgressCounter(recorder, LoadStage.Uploading, 0).Complete();

        using var device = new FakeArtifactDevice();
        recorder.Add(device, new DeviceCodeStatistics(10, 4, 10, 6, 1, TimeSpan.FromMilliseconds(5)));
        recorder.Add(device, new DeviceCodeStatistics(2, 2, 2, 2, 0, TimeSpan.Zero));
        var stats = recorder.Snapshot(null);

        Assert.Equal(3, forwarded.Count);
        Assert.True(stats.TimeOf(LoadStage.Compiling) >= TimeSpan.FromMilliseconds(25), stats.ToString());
        Assert.Equal(TimeSpan.Zero, stats.TimeOf(LoadStage.Uploading));
        Assert.Equal(TimeSpan.Zero, stats.TimeOf(LoadStage.Reading));
        var only = Assert.Single(stats.Devices);
        Assert.Equal(("Fake GPU", "fake"), (only.Device, only.Provider));
        Assert.Equal(new DeviceCodeStatistics(12, 6, 12, 8, 1, TimeSpan.FromMilliseconds(5)), stats.Code);
        Assert.Equal(6, stats.Code.KernelsCompiled);
        Assert.Equal(4, stats.Code.PipelinesCompiled);
    }
}
