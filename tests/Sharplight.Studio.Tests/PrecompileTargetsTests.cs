using Microsoft.Extensions.DependencyInjection;
using Sharplight.Runtime;
using Sharplight.Studio.Services.Inspection;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Precompile;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.Tests;

/// <summary>
/// *Precompile for other devices*: known device models with the target machine's driver and optional components, profile files, the
/// run for them through the library's precompile, and the result in the package inspector's Artifacts tab.
/// </summary>
public sealed class PrecompileTargetsTests
{
    private static readonly KnownDevice s_rtx4090 = new("cuda", "rtx-4090", "NVIDIA GeForce RTX 4090", "Ada, 128 SMs, 24 GB", [DeviceFeatures.LibraryGemm]);
    private static readonly KnownDevice s_t4 = new("cuda", "t4", "Tesla T4", "Turing, 40 SMs, 16 GB", []);

    [Fact]
    public async Task KnownModelsWithDriverAndCublasLtArePrecompiledForWithoutTheDevices()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "small", DisplayName = "small.slm", Path = path, Format = "SLM" });
        services.Precompiler.Known.AddRange([s_rtx4090, s_t4]);
        var options = new List<(string Id, string? Driver, string[] Optional)>();
        var create = services.Precompiler.CreateKnown;
        services.Precompiler.CreateKnown = (device, known) =>
        {
            options.Add((device.Id, known.Driver, [.. known.OptionalFeatures]));
            return create(device, known);
        };
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        var entry = library.Entries.Single();

        library.OpenPrecompileTargets(entry);
        var panel = Assert.IsType<PrecompileTargetsViewModel>(library.PrecompileTargetsPanel);
        Assert.True(library.IsPanelOpen);
        Assert.True(panel.HasKnownDevices);
        Assert.False(panel.IncludeThisMachine);
        Assert.Equal(["cuda · NVIDIA GeForce RTX 4090", "cuda · Tesla T4"], panel.KnownDevices.Select(d => d.Title));
        var cublas = Assert.Single(panel.OptionalFeatures);
        Assert.Contains("cuBLASLt", cublas.Title, StringComparison.Ordinal);

        panel.KnownDevices[0].IsSelected = true;
        panel.KnownDevices[1].IsSelected = true;
        panel.Driver = " 12.4 ";
        cublas.IsSelected = true;
        await panel.PrecompileCommand.ExecuteAsync(null);

        Assert.Null(library.PrecompileTargetsPanel);
        // cuBLASLt only goes into the profile of the model that can have it.
        Assert.Equal([("rtx-4090", "12.4", new[] { DeviceFeatures.LibraryGemm }), ("t4", "12.4", Array.Empty<string>())],
            options.Select(o => (o.Id, o.Driver, o.Optional)));
        var targets = Assert.Single(services.Precompiler.Targets);
        Assert.False(targets.LocalDevices);
        Assert.Equal(["NVIDIA GeForce RTX 4090 (not present)", "Tesla T4 (not present)"], targets.Profiles.Select(p => p.Name));
        Assert.Equal([DeviceFeatures.LibraryGemm], targets.Profiles[0].Features);
        Assert.NotNull(entry.PrecompileStatus);
    }

    [Fact]
    public async Task ProfileFilesAreReadAndCheckedAgainstTheProviders()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        var good = tmp.File("radv.json");
        File.WriteAllText(good, Profile("vulkan", "AMD Radeon").ToJson());
        var foreign = tmp.File("metal.json");
        File.WriteAllText(foreign, Profile("metal", "Apple M4").ToJson());
        var broken = tmp.File("broken.json");
        File.WriteAllText(broken, "{ not json");
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "small", DisplayName = "small.slm", Path = path, Format = "SLM" });
        services.Precompiler.CompilesFor = profile => profile.Provider == "vulkan";
        services.Platform.PickedFiles = [good, foreign, broken, good];
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        library.OpenPrecompileTargets(library.Entries.Single());
        var panel = library.PrecompileTargetsPanel!;
        Assert.False(panel.HasKnownDevices);

        // Nothing chosen yet.
        await panel.PrecompileCommand.ExecuteAsync(null);
        Assert.Contains("Choose a device model", panel.Error, StringComparison.Ordinal);
        Assert.Empty(services.Precompiler.Targets);

        await panel.AddProfileFileCommand.ExecuteAsync(null);
        var file = Assert.Single(panel.ProfileFiles);
        Assert.Equal("vulkan · AMD Radeon", file.Title);
        Assert.Contains("metal.json: no execution provider", panel.Error, StringComparison.Ordinal);
        Assert.Contains("broken.json", panel.Error, StringComparison.Ordinal);

        panel.IncludeThisMachine = true;
        await panel.PrecompileCommand.ExecuteAsync(null);
        var targets = Assert.Single(services.Precompiler.Targets);
        Assert.True(targets.LocalDevices);
        Assert.Equal("AMD Radeon (not present)", Assert.Single(targets.Profiles).Name);
    }

    [Fact]
    public async Task ARejectedDriverVersionKeepsThePanelOpen()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteSmall(path);
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "small", DisplayName = "small.slm", Path = path, Format = "SLM" });
        services.Precompiler.Known.Add(s_rtx4090);
        services.Precompiler.CreateKnown = (_, options) => throw new ArgumentException($"Cannot parse driver version '{options.Driver}'.", "options");
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        library.OpenPrecompileTargets(library.Entries.Single());
        var panel = library.PrecompileTargetsPanel!;
        panel.KnownDevices[0].IsSelected = true;
        panel.Driver = "thirteen";

        await panel.PrecompileCommand.ExecuteAsync(null);
        Assert.Same(panel, library.PrecompileTargetsPanel);
        Assert.Equal("cuda:rtx-4090: Cannot parse driver version 'thirteen'.", panel.Error);
        Assert.Empty(services.Precompiler.Targets);
    }

    [Fact]
    public async Task TheRealServiceCompilesAShippedProfileAndTheInspectorShowsIt()
    {
        using var tmp = new TempDir();
        var path = tmp.File("model.slm");
        TestPackages.WriteDescribed(path);
        using var container = new ServiceCollection().AddSharplight().AddStudioProviders().BuildServiceProvider();
        var precompiler = new PrecompileService(new FakeSettings(), EngineServices.From(container));
        var llvmpipe = DeviceProfile.Load(RepositoryFile("samples", "Sharplight.Convert", "Profiles", "llvmpipe.json"));
        Assert.True(precompiler.CanCompileFor(llvmpipe));
        using var services = new TestServices();
        services.Library.Entries.Add(new LibraryEntry { Id = "described", DisplayName = "described.slm", Path = path, Format = "SLM" });
        services.Precompiler.RunTargets = precompiler.PrecompileAsync;
        var library = new LibraryViewModel(services.Services, new FakeNavigator());
        await library.RefreshAsync();
        var entry = library.Entries.Single();
        var unsupported = llvmpipe.WithoutFeatures([], "Nowhere");
        unsupported = DeviceProfile.FromJson(unsupported.ToJson().Replace("\"vulkan\"", "\"nowhere\"", StringComparison.Ordinal));

        var profiles = new List<DeviceProfile> { llvmpipe.WithoutFeatures([], llvmpipe.Name + PrecompileTargetsViewModel.OfflineSuffix), unsupported };
        // Studio builds with the CUDA provider on linux-x64 / win-x64: a known model's PTX needs NVRTC only, not the GPU or its driver.
        // NVRTC comes from Sharplight.Cuda.Runtime's redistributables or a CUDA install; CI's Build step has neither (#384).
        bool nvrtc = NvrtcInstalled();
        var rtx4090 = nvrtc ? precompiler.KnownDevices().FirstOrDefault(d => d.QualifiedId == "cuda:rtx-4090") : null;
        TestContext.Current.SendDiagnosticMessage(rtx4090 is not null ? "CUDA profile cuda:rtx-4090 included" : $"no CUDA profile (NVRTC {(nvrtc ? "found, no CUDA provider" : "not installed")})");
        if (rtx4090 is not null)
        {
            profiles.Add(precompiler.CreateKnownProfile(rtx4090, new KnownDeviceOptions { Driver = "13.0" }));
        }

        await library.PrecompileAsync(entry, new PrecompileTargets(false, profiles));
        var row = entry.PrecompileRows.Single(r => r.Device.EndsWith(PrecompileTargetsViewModel.OfflineSuffix, StringComparison.Ordinal));
        Assert.Equal("vulkan", row.Provider);
        Assert.False(row.IsSkipped);
        Assert.True(entry.PrecompileRows.Single(r => r.Provider == "nowhere").IsSkipped);
        Assert.DoesNotContain(entry.PrecompileRows, r => r.Provider == "cpu");
        if (rtx4090 is not null)
        {
            var cuda = entry.PrecompileRows.Single(r => r.Provider == "cuda");
            Assert.False(cuda.IsSkipped, cuda.Status);
        }

        // The CUDA profile stores its PTX and, unless kernel binaries are disabled, its sm_89 cubins (cubin-arch, #250) as a second set.
        bool archCubins = rtx4090 is not null && !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.KernelBinaries);
        int sets = 1 + (rtx4090 is null ? 0 : 1) + (archCubins ? 1 : 0);
        Assert.Contains($"Stored {sets} artifact set{(sets == 1 ? "" : "s")}", entry.PrecompileStatus, StringComparison.Ordinal);

        await library.ShowArtifactsAsync(entry);
        var inspector = library.Inspector!;
        Assert.Equal((int)InspectorTab.Artifacts, inspector.SelectedTab);
        var artifacts = inspector.Package!.Artifacts;
        var stage = Assert.Single(artifacts.Stages, s => s.Provider == "vulkan");
        Assert.Equal("Portable code", stage.Stage);
        Assert.Contains("subgroup size 8", stage.Target, StringComparison.Ordinal);
        if (rtx4090 is not null)
        {
            var cuda = artifacts.Stages.Where(s => s.Provider == "cuda").ToList();
            Assert.Single(cuda, s => s.Stage == "Portable code");
            if (archCubins)
            {
                var cubins = Assert.Single(cuda, s => s.Stage == "Device code");
                Assert.Contains("sm_89", cubins.Target + cubins.Detail, StringComparison.Ordinal);
            }

            Assert.Equal(archCubins ? 2 : 1, cuda.Count);
        }
    }

    private static DeviceProfile Profile(string provider, string name) => new()
    {
        Provider = provider,
        Name = name,
        CodeTarget = "spirv_1_6",
        SubgroupSize = 64,
        MaxSharedMemory = 65536,
    };

    /// <summary>Whether the CUDA provider is built into Studio and finds NVRTC (its <c>NvrtcTranslator.NvrtcVersion</c>, internal to Sharplight.Cuda).</summary>
    private static bool NvrtcInstalled()
        => Type.GetType("Sharplight.Cuda.NvrtcTranslator, Sharplight.Cuda")?.GetProperty("NvrtcVersion")?.GetValue(null) is not null;

    private static string RepositoryFile(params string[] parts)
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "Sharplight.slnx")))
        {
            directory = directory.Parent;
        }

        Assert.NotNull(directory);
        return Path.Combine([directory.FullName, .. parts]);
    }
}
