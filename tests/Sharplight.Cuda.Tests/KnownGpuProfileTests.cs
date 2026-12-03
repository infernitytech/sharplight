using Sharplight.Runtime;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Profiles of NVIDIA GPU models that are not present (<see cref="IKnownDeviceCatalog"/> on <see cref="CudaProvider"/>): built from
/// the model table without a driver, equal to what a live device of the model exports, and their PTX serves that device's loads.
/// Only the last two need a GPU (one listed in the table).
/// </summary>
public sealed class KnownGpuProfileTests
{
    [Fact]
    public void ModelIdsAreUniqueLowerCaseAndQualified()
    {
        var known = new CudaProvider().KnownDevices;

        Assert.NotEmpty(known);
        Assert.Equal(known.Count, known.Select(d => d.Id).Distinct(StringComparer.OrdinalIgnoreCase).Count());
        Assert.All(known, d =>
        {
            Assert.Equal("cuda", d.Provider);
            Assert.Equal(d.Id.ToLowerInvariant(), d.Id);
            Assert.DoesNotContain(':', d.Id);
            Assert.Equal("cuda:" + d.Id, d.QualifiedId);
        });
    }

    [Fact]
    public void ProfileFollowsTheModelsSpecification()
    {
        var profile = new CudaProvider().CreateKnownProfile("RTX-4090");

        Assert.Equal("cuda", profile.Provider);
        Assert.Equal("NVIDIA GeForce RTX 4090", profile.Name);
        Assert.Equal("ptx_89", profile.CodeTarget);
        Assert.Equal(32, profile.SubgroupSize);
        Assert.Equal(99 * 1024, profile.MaxSharedMemory);
        Assert.Equal(24L << 30, profile.TotalMemory);
        Assert.Equal("128", profile.Properties["compute_units"]);
        Assert.Equal("13.0", profile.Properties["cuda_driver"]);
        Assert.Equal("cuda:rtx-4090", profile.Properties["known_device"]);
        Assert.False(profile.Properties.ContainsKey("pci_bus_id"));
        // Without cuBLASLt on the target the library GEMM is left out; everything else is the compute capability's feature set, plus the
        // half-rate f32 accumulation of a GeForce card.
        Assert.Equal(DeviceFeatures.Effective(new HashSet<string>(CudaDeviceProperties.FeaturesFor(89)) { DeviceFeatures.HalfRateF32Accumulation })
            .Order(StringComparer.Ordinal), profile.Features);
    }

    [Fact]
    public void DriverAndOptionalFeaturesShapeTheFeatures()
    {
        var provider = new CudaProvider();
        var options = new KnownDeviceOptions { Driver = "13.2" };
        options.OptionalFeatures.Add(DeviceFeatures.LibraryGemm);
        options.DisabledFeatures.Add(DeviceFeatures.NativeAttention);

        var profile = provider.CreateKnownProfile("rtx-pro-4500-blackwell", options);

        Assert.Equal("ptx_120", profile.CodeTarget);
        Assert.Equal("82", profile.Properties["compute_units"]);
        Assert.Equal("13.2", profile.Properties["cuda_driver"]);
        Assert.Contains(DeviceFeatures.LibraryGemm, profile.Features);
        Assert.Contains(DeviceFeatures.BlockScaledFp8, profile.Features);
        Assert.Contains(DeviceFeatures.BlockScaledFp4, profile.Features);
        Assert.DoesNotContain(DeviceFeatures.NativeAttention, profile.Features);
        // A professional card: f32 accumulation at full rate.
        Assert.DoesNotContain(DeviceFeatures.HalfRateF32Accumulation, profile.Features);
        Assert.True(provider.CanCompileFor(profile));
        // The JSON round trip keeps what compilation reads.
        var copy = DeviceProfile.FromJson(profile.ToJson());
        Assert.Equal(profile.Features, copy.Features);
        Assert.Equal(profile.Properties["compute_units"], copy.Properties["compute_units"]);
    }

    [Theory]
    [InlineData("tesla-t4", 75, 64 * 1024)]
    [InlineData("a100-80gb", 80, 163 * 1024)]
    [InlineData("h100-sxm", 90, 227 * 1024)]
    [InlineData("b200", 100, 227 * 1024)]
    [InlineData("rtx-5090", 120, 99 * 1024)]
    public void SharedMemoryIsTheComputeCapabilitysOptInMaximum(string id, int computeCapability, long sharedMemory)
    {
        var profile = new CudaProvider().CreateKnownProfile(id);

        Assert.Equal(CudaCodeGenerator.CodeTargetOf(computeCapability), profile.CodeTarget);
        Assert.Equal(DiagnosticSwitches.MaxSharedMemory is null ? sharedMemory : profile.MaxSharedMemory, profile.MaxSharedMemory);
    }

    [Theory]
    [InlineData("no-such-gpu", null, null)]
    [InlineData("rtx-4090", "12.8", null)]
    [InlineData("rtx-4090", "thirteen", null)]
    [InlineData("tesla-t4", null, DeviceFeatures.LibraryGemm)]
    [InlineData("rtx-4090", null, DeviceFeatures.NativeAttention)]
    public void RejectsUnknownModelsOldDriversAndForeignOptionalFeatures(string id, string? driver, string? optional)
    {
        var options = new KnownDeviceOptions { Driver = driver };
        if (optional is not null)
        {
            options.OptionalFeatures.Add(optional);
        }

        Assert.Throws<ArgumentException>(() => new CudaProvider().CreateKnownProfile(id, options));
    }

    [Fact]
    public void CatalogFindsTheProviderByName()
    {
        using var cuda = new CudaProvider();
        var catalog = new ExecutionProviderCatalog([cuda]);

        Assert.Contains(catalog.KnownDevices(), d => d.QualifiedId == "cuda:h100-sxm");
        Assert.True(catalog.TryCreateKnownProfile("cuda", "h100-sxm", null, out var profile));
        Assert.Equal("ptx_90", profile.CodeTarget);
        Assert.False(catalog.TryCreateKnownProfile("vulkan", "h100-sxm", null, out _));
        Assert.False(catalog.TryCreateKnownProfile("cuda", "h100", null, out _));
    }

    /// <summary>The profile of the live GPU's model equals the live device's own profile in everything code generation reads.</summary>
    [Fact]
    public void KnownProfileOfTheLiveGpuEqualsItsExportedProfile()
    {
        var (provider, info, id) = LiveKnownGpu();
        using var device = provider.OpenDevice(info);
        var live = device.CreateProfile()!;

        var known = provider.CreateKnownProfile(id, LiveTarget(info));

        Assert.Equal(live.Name, known.Name);
        Assert.Equal(live.Kind, known.Kind);
        Assert.Equal(live.CodeTarget, known.CodeTarget);
        Assert.Equal(live.SubgroupSize, known.SubgroupSize);
        Assert.Equal(live.MaxSharedMemory, known.MaxSharedMemory);
        Assert.Equal(live.Features, known.Features);
        Assert.Equal(live.SubmissionBudgetMs, known.SubmissionBudgetMs);
        Assert.Equal(live.ConcurrentWorkgroups, known.ConcurrentWorkgroups);
        Assert.Equal(live.Properties["compute_units"], known.Properties["compute_units"]);
    }

    /// <summary>PTX compiled for the known profile, without the device, serves every kernel the live device's load asks for.</summary>
    [Fact]
    public async Task PtxForTheKnownProfileServesTheLiveDevice()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var (provider, info, id) = LiveKnownGpu();
        var noStore = new DeviceOptions { UseCompilationCache = false };
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(provider.CreateKnownProfile(id, LiveTarget(info)), CudaCodeTests.Workload)
        {
            DeviceOptions = noStore,
        }, TestContext.Current.CancellationToken);
        Assert.NotEmpty(portable.Entries);

        using var device = provider.OpenDevice(info, noStore);
        var artifacts = new CompilationArtifacts(new MemoryStore([portable.ToArtifactSet()]));
        CudaCodeTests.Workload(device, artifacts, TestContext.Current.CancellationToken);

        var code = Assert.Single(artifacts.Recorded, set => ArtifactDescriptor.Get(set.Descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Code);
        Assert.Equal(code.Entries.Count, code.FallbackHits);
    }

    /// <summary>
    /// The architecture's cubins compiled for the known profile without the device (#250) serve every kernel of the live device's load:
    /// nothing is linked from PTX. Also reports the kernel load time against the driver's PTX JIT.
    /// </summary>
    [Fact]
    public async Task ArchitectureCubinsForTheKnownProfileServeTheLiveDevice()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var (provider, info, id) = LiveKnownGpu();
        var noStore = new DeviceOptions { UseCompilationCache = false };
        var sets = await ((IOfflineDeviceCodeCompiler)provider).CompileWithDeviceCodeAsync(new PortableCompilationRequest(provider.CreateKnownProfile(id, LiveTarget(info)), CudaCodeTests.Workload)
        {
            DeviceOptions = noStore,
        }, TestContext.Current.CancellationToken);
        Assert.NotEmpty(sets.DeviceCode.Entries);

        long ptxTicks;
        using (var jit = (CudaDevice)provider.OpenDevice(info, noStore))
        {
            CudaCodeTests.Workload(jit, new CompilationArtifacts(new MemoryStore([sets.Portable.ToArtifactSet()])), TestContext.Current.CancellationToken);
            Assert.True(jit.CubinsLinked > 0);
            ptxTicks = jit.KernelLoadTicks;
        }

        using var device = (CudaDevice)provider.OpenDevice(info, noStore);
        CudaCodeTests.Workload(device, new CompilationArtifacts(new MemoryStore([sets.Portable.ToArtifactSet(), sets.DeviceCode.ToArtifactSet()])),
            TestContext.Current.CancellationToken);

        Assert.Equal(0, device.CubinsLinked);
        Assert.Equal(0, device.ArchCubinsRejected);
        Assert.Equal(sets.DeviceCode.Entries.Count, device.ArchCubinsLoaded);
        TestContext.Current.SendDiagnosticMessage(
            $"{info.Name}: {device.ArchCubinsLoaded} kernels, load {System.Diagnostics.Stopwatch.GetElapsedTime(0, ptxTicks).TotalMilliseconds:F0} ms from PTX (driver JIT), " +
            $"{System.Diagnostics.Stopwatch.GetElapsedTime(0, device.KernelLoadTicks).TotalMilliseconds:F0} ms from {CudaCodeGenerator.ArchOf(device.Properties.ComputeCapability)} cubins");
    }

    private static (CudaProvider Provider, DeviceInfo Info, string Id) LiveKnownGpu()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        foreach (var info in provider.GetDevices())
        {
            if (provider.KnownDevices.FirstOrDefault(d => d.Name == info.Name) is { } known)
            {
                return (provider, info, known.Id);
            }
        }

        Assert.Skip("No CUDA device of a known model: " + string.Join(", ", provider.GetDevices().Select(d => d.Name)));
        return default;
    }

    /// <summary>The target machine of the live device: its driver and whether cuBLASLt is installed.</summary>
    private static KnownDeviceOptions LiveTarget(DeviceInfo info)
    {
        var options = new KnownDeviceOptions { Driver = info.Driver };
        if (info.Features.Contains(DeviceFeatures.LibraryGemm))
        {
            options.OptionalFeatures.Add(DeviceFeatures.LibraryGemm);
        }

        return options;
    }
}
