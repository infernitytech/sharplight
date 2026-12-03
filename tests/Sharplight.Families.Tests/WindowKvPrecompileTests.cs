using Sharplight.Cuda;
using Sharplight.Llm;
using Sharplight.Metal;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Tasks;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// Offline precompilation of models with window-sized KV caches (#652): Gemma 3 and Gemma 4 sessions fill fixed block tables when they are
/// created, which compile-only segments (<see cref="ICompiledSegment.CanExecute"/> false) must not take. Each package is precompiled for
/// a Vulkan, a CUDA and a Metal device profile (no device needed; the CUDA profile needs NVRTC), with the paged batch decoder too, and
/// stores a code set per provider; where a CUDA GPU of a known model is present, the package then loads on it without compiling a kernel.
/// </summary>
[Collection(WindowKvPrecompileCollection.Name)]
public sealed class WindowKvPrecompileTests : IDisposable
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");

    /// <summary>
    /// Rows per pass: few enough that the session's ring of window-sized caches (window + rows) at most halves the 4096-row context, as on
    /// the customer's M1 Pro; the automatic 2048 rows of a large GPU profile give no window-sized session.
    /// </summary>
    private const int BatchTokens = 64;

    private readonly string _directory = Directory.CreateTempSubdirectory("sharplight-window-precompile-").FullName;

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    [Theory]
    [InlineData("gguf/tiny-random-gemma3-vl-f32.gguf")]
    [InlineData("gguf/tiny-random-gemma4-vl-f32.gguf")]
    public async Task WindowCacheModelsPrecompileForOfflineProfiles(string name)
    {
        string source = Path.Combine(Models, name);
        Assert.SkipUnless(File.Exists(source), $"{source} not present (artifacts models/tiny-siglip-vl-assets-issue-98, models/tiny-gemma4-vl-assets-issue-104).");
        string package = Path.Combine(_directory, Path.GetFileNameWithoutExtension(name) + ".slm");
        TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);

        var ct = TestContext.Current.CancellationToken;
        using var cuda = new CudaProvider();
        var targets = new List<PrecompileTarget>
        {
            PrecompileTarget.Profile(new VulkanProvider(), DeviceProfile.Load(RepositoryFile("samples", "Sharplight.Convert", "Profiles", "rtx-pro-6000-blackwell.json"))),
            PrecompileTarget.Profile(new MetalProvider(), MetalProfile()),
        };
        var live = LiveKnownCudaGpu(cuda);
        bool nvrtc = NvrtcInstalled();
        if (nvrtc)
        {
            targets.Add(PrecompileTarget.Profile(cuda, live is { } gpu ? cuda.CreateKnownProfile(gpu.Id, LiveTarget(gpu.Info)) : cuda.CreateKnownProfile("rtx-4090")));
        }

        var logs = new List<string>();
        int compiledBefore = SlangCompiler.Statistics.Compiled;
        var report = await TestHost.Packages.PrecompileAsync(package, targets, new PrecompileOptions { BatchTokens = BatchTokens, Slots = 2 }, new MessageLog(logs), ct);

        var failures = report.Skipped.Where(s => s.Failed).ToList();
        Assert.True(failures.Count == 0, string.Join("\n", failures.Select(f => $"{f.Provider} {f.Device}: {f.Reason}")));
        Assert.Empty(report.Skipped);
        Assert.True(SlangCompiler.Statistics.Compiled > compiledBefore, "the precompile compiled no kernel: the count below proves nothing");
        // The sessions really had window-sized caches (whose block-table inputs failed before #652), on every profile.
        Assert.Equal(targets.Count, logs.Count(l => l.StartsWith("Compiled 'decode', window-sized caches", StringComparison.Ordinal)));
        var providers = ModelPackage.ReadArtifactSets(package).Select(s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Provider)).ToHashSet();
        Assert.Contains("vulkan", providers);
        Assert.Contains("metal", providers);
        Assert.Equal(nvrtc, providers.Contains("cuda"));

        if (live is not { } device)
        {
            TestContext.Current.SendDiagnosticMessage(nvrtc ? "No CUDA GPU of a known model: the load is not checked." : "No NVRTC: no CUDA profile.");
            return;
        }

        // The offline PTX serves a load on the live GPU: nothing is compiled (the user kernel cache is off).
        using var opened = cuda.OpenDevice(device.Info, new DeviceOptions { UseCompilationCache = false });
        int before = SlangCompiler.Statistics.Compiled;
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = package,
            Devices = [new DeviceSlot { Device = opened }],
            ContextLength = PrecompileOptions.DefaultContextLength,
            MaxBatchTokens = BatchTokens,
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var session = model.CreateSession();
        Assert.Equal(0, SlangCompiler.Statistics.Compiled - before);
        Assert.NotNull(session.Compiled.Graph.TryInput(InputRole.KvWindowBlockTable));
        float[] logits = session.Process([2, 10, 20, 30]);
        Assert.All(logits, v => Assert.True(float.IsFinite(v)));
    }

    private static DeviceProfile MetalProfile() => new()
    {
        Provider = "metal",
        Name = "Apple M1 Pro (profile)",
        Vendor = "Apple",
        Kind = DeviceKind.IntegratedGpu,
        CodeTarget = "metal",
        SubgroupSize = 32,
        MaxSharedMemory = 32768,
        Features = [DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.MatrixF16Small, DeviceFeatures.IntDot],
        ConcurrentWorkgroups = 64,
    };

    private static (DeviceInfo Info, string Id)? LiveKnownCudaGpu(CudaProvider provider)
    {
        if (!provider.CheckAvailability().IsAvailable)
        {
            return null;
        }

        foreach (var info in provider.GetDevices())
        {
            if (provider.KnownDevices.FirstOrDefault(d => d.Name == info.Name) is { } known)
            {
                return (info, known.Id);
            }
        }

        return null;
    }

    private static KnownDeviceOptions LiveTarget(DeviceInfo info)
    {
        var options = new KnownDeviceOptions { Driver = info.Driver };
        if (info.Features.Contains(DeviceFeatures.LibraryGemm))
        {
            options.OptionalFeatures.Add(DeviceFeatures.LibraryGemm);
        }

        return options;
    }

    /// <summary>Whether NVRTC loads (a known CUDA profile's PTX needs it, not the GPU).</summary>
    private static bool NvrtcInstalled()
        => Type.GetType("Sharplight.Cuda.NvrtcTranslator, Sharplight.Cuda")?.GetProperty("NvrtcVersion")?.GetValue(null) is not null;

    private static string RepositoryFile(params string[] parts)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Sharplight.slnx")))
            {
                return Path.Combine([dir.FullName, .. parts]);
            }
        }

        throw new FileNotFoundException("Repository root not found.");
    }

    /// <summary>Collects the plain messages of a package operation, synchronously.</summary>
    private sealed class MessageLog(List<string> lines) : IProgress<PackageProgress>
    {
        public void Report(PackageProgress value)
        {
            if (value is not PrecompileProgress)
            {
                lines.Add(value.Message);
            }
        }
    }
}
