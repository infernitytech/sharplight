using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Precompile;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Inspector;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.Tests;

/// <summary>
/// The inspector's *Check on this machine* and *Prune* (#686) with the real <see cref="PrecompileService"/> on a Vulkan GPU (#704): a package
/// precompiled for the first Vulkan GPU, whose device-code set is then rewritten as a driver update would leave it (another binary key or
/// pipeline cache id, and driver), shows that set stale with the driver keys, prunes it with compaction, and the re-check finds no stale set. Skipped without a
/// Vulkan GPU. <c>SHARPLIGHT_TEST_ARTIFACT_SLM</c> names a real package to copy instead of the small test package (its artifact sets are
/// stripped first; e.g. Qwen3-0.6B converted with <c>sharplight-convert convert</c>).
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class InspectorArtifactCheckGpuTests
{
    [Fact]
    public async Task A_driver_stale_vulkan_set_is_shown_pruned_and_gone_on_the_recheck()
    {
        var ct = TestContext.Current.CancellationToken;
        using var container = new ServiceCollection().AddSharplight().AddStudioProviders().BuildServiceProvider();
        var engine = EngineServices.From(container);
        var vulkan = engine.Providers.Discover().Where(p => p.Provider.Name == "vulkan" && p.Availability.IsAvailable).Select(p => p.Provider).FirstOrDefault();
        Assert.SkipWhen(vulkan is null, "no Vulkan provider");
        var gpu = vulkan.GetDevices().FirstOrDefault(d => d.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu);
        Assert.SkipWhen(gpu is null, "no Vulkan GPU (llvmpipe only)");

        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        var source = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_ARTIFACT_SLM");
        if (string.IsNullOrEmpty(source))
        {
            TestPackages.WriteDescribed(path);
        }
        else
        {
            File.Copy(source, path);
            TestHost.Packages.RemoveArtifactSets(path, (_, _) => true, cancellationToken: ct);
        }

        // As `sharplight-convert precompile --device vulkan:<i>`: portable code, then device code for the GPU.
        var precompiler = new PrecompileService(new FakeSettings(), engine);
        var options = PrecompileService.CreateOptions(new FakeSettings().Current, engine.Storage, null);
        var report = await engine.Packages.PrecompileAsync(path, [PrecompileTarget.Device(vulkan, gpu)], options, null, ct);
        TestContext.Current.SendDiagnosticMessage($"precompiled on {gpu.Name}: {string.Join("; ", ModelPackage.Inspect(path).ArtifactSets.Select(s => $"{s.Id} {s.EntryCount} entries"))}");
        var binary = ModelPackage.Inspect(path).ArtifactSets.Single(s => s.Tier == ArtifactTiers.Binary
            && ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Provider) == "vulkan");
        var (staleId, staleKey) = MakeDriverStale(path, binary.Id, ct);

        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "gpu", DisplayName = "model.slm", Path = path, Format = "SLM" });
        services.Precompiler.RunCheck = precompiler.CheckArtifactsAsync;
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        await library.ShowArtifactsAsync(library.Entries.Single());
        var inspector = Assert.IsType<PackageInspectorViewModel>(library.Inspector);
        var artifacts = inspector.Package!.Artifacts;

        await artifacts.CheckDevicesCommand.ExecuteAsync(null);

        TestContext.Current.SendDiagnosticMessage(Describe("check", artifacts));
        Assert.True(artifacts.HasChecked);
        // One row per Vulkan device: on a host with several GPUs of this model (fedora-ws, 2x RTX 4090, #2152) each shows the set stale.
        var devices = artifacts.Devices.Where(d => d.Provider == "vulkan" && d.Device.Contains(gpu.Name, StringComparison.Ordinal)).ToList();
        Assert.NotEmpty(devices);
        Assert.All(devices, d =>
        {
            Assert.True(d.HasStale);
            Assert.Contains("1 stale", d.Summary, StringComparison.Ordinal);
        });
        var stale = artifacts.Sets.Single(s => s.Id == staleId);
        Assert.True(stale.IsStale);
        Assert.StartsWith("Stale on ", stale.MachineStatus, StringComparison.Ordinal);
        var row = stale.DeviceStatuses.First(r => r.IsStale);
        Assert.Contains(staleKey, row.Detail, StringComparison.Ordinal);
        var code = artifacts.Sets.Single(s => s.Tier == ArtifactTiers.Code && s.Provider == "vulkan");
        Assert.False(code.IsStale);
        Assert.StartsWith("Used by ", code.MachineStatus, StringComparison.Ordinal);
        Assert.Equal([staleId], artifacts.StaleSets);
        Assert.Equal("Prune 1 stale set", artifacts.PruneLabel);
        Assert.True(artifacts.CompactAfterPrune);
        long before = new FileInfo(path).Length;

        await artifacts.PruneStaleCommand.ExecuteAsync(null);

        var after = inspector.Package!.Artifacts;
        TestContext.Current.SendDiagnosticMessage(Describe("re-check", after));
        Assert.NotSame(artifacts, after);
        Assert.DoesNotContain(after.Sets, s => s.Id == staleId);
        Assert.True(after.HasChecked);
        Assert.False(after.HasStaleSets);
        Assert.StartsWith("Removed 1 stale artifact set; the file shrank by", after.CheckStatus, StringComparison.Ordinal);
        Assert.True(new FileInfo(path).Length < before);
        Assert.DoesNotContain(ModelPackage.Inspect(path).ArtifactSets, s => s.Id == staleId);
        var afterDevices = after.Devices.Where(d => d.Provider == "vulkan" && d.Device.Contains(gpu.Name, StringComparison.Ordinal)).ToList();
        Assert.Equal(devices.Count, afterDevices.Count);
        Assert.All(afterDevices, d => Assert.False(d.HasStale));
    }

    /// <summary>
    /// Stores the set <paramref name="id"/> again under the descriptor a driver update leaves behind (another driver version, and another
    /// pipeline binary key for kernel binaries or pipeline cache id for a pipeline cache, which NVIDIA drivers store instead since #1324)
    /// and removes the original; returns the new set's id and the descriptor key that makes it stale.
    /// </summary>
    private static (string Id, string Key) MakeDriverStale(string path, string id, CancellationToken cancellationToken)
    {
        var original = ModelPackage.Inspect(path).ArtifactSets.Single(s => s.Id == id);
        var set = ModelPackage.ReadArtifactSets(path).Single(s => s.Descriptor.Count == original.Descriptor.Count
            && s.Descriptor.All(p => original.Descriptor.TryGetValue(p.Key, out var value) && value == p.Value));
        string staleKey = set.Descriptor.ContainsKey(ArtifactDescriptorKeys.BinaryKey) ? ArtifactDescriptorKeys.BinaryKey : ArtifactDescriptorKeys.CacheId;
        var descriptor = new Dictionary<string, string>(set.Descriptor, StringComparer.Ordinal)
        {
            [staleKey] = "0123456789ABCDEF",
            [ArtifactDescriptorKeys.Driver] = (Convert.ToUInt32(set.Descriptor[ArtifactDescriptorKeys.Driver], 16) - 1).ToString("x", CultureInfo.InvariantCulture),
        };
        var stale = new ArtifactSet(descriptor);
        foreach (var (key, data) in set.Entries)
        {
            stale.Put(key, data);
        }

        Assert.Equal(1, TestHost.Packages.RemoveArtifactSets(path, (setId, _) => setId == id, cancellationToken: cancellationToken));
        return (Assert.Single(TestHost.Packages.AddArtifacts(path, [stale], cancellationToken: cancellationToken)), staleKey);
    }

    private static string Describe(string title, ArtifactsViewModel artifacts)
        => $"{title}: {artifacts.CheckStatus}{Environment.NewLine}"
            + string.Join(Environment.NewLine, artifacts.Devices.Select(d => $"  device {d.Provider} {d.Device}: {d.Summary}")) + Environment.NewLine
            + string.Join(Environment.NewLine, artifacts.Sets.Select(s => $"  set {s.Id}: {s.MachineStatus}"
                + string.Concat(s.DeviceStatuses.Select(r => $"{Environment.NewLine}    {r.Device}: {r.Status} {r.Detail}"))));
}
