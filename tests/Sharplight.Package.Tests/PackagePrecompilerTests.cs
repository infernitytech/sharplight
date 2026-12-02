using Sharplight.Cpu;
using Sharplight.Runtime;
using Sharplight.Storage;
using Xunit;

namespace Sharplight.Package.Tests;

/// <summary>
/// <see cref="PackagePrecompiler"/> over the two-stage provider contract: portable code then device code per device, sharing between
/// identical devices, empty stages of the CPU, skipped providers, the in-place write (round trip, idempotence, crash safety).
/// </summary>
public sealed class PackagePrecompilerTests
{
    private static readonly Lazy<IComputeDevice> s_cpu = new(() =>
    {
        var provider = new CpuProvider();
        return provider.OpenDevice(provider.GetDevices()[0]);
    });

    private static PrecompileOptions Options => new() { SymbolBounds = new Dictionary<string, long> { ["T"] = 4 } };

    [Fact]
    public async Task IdenticalDevicesShareTheirCodeAndEveryStageIsStored()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        // Two identical GPUs (same driver) and one on another driver.
        var provider = new FakeCodeProvider(s_cpu.Value, ["1", "1", "2"]);
        var progress = new List<PrecompileProgress>();
        var report = await PackagePrecompiler.PrecompileAsync(path, [provider], Options, new SyncProgress(progress.Add), TestContext.Current.CancellationToken);

        Assert.Equal(1, provider.PortableCalls);
        Assert.Equal(2, provider.DeviceCalls);
        Assert.Equal(3, report.Devices.Count);
        Assert.Null(report.Devices[0].Portable!.SharedWith);
        Assert.Equal("Recording GPU 0", report.Devices[1].Portable!.SharedWith);
        Assert.Equal("Recording GPU 0", report.Devices[1].DeviceCode!.SharedWith);
        Assert.Null(report.Devices[2].DeviceCode!.SharedWith);
        Assert.Equal(3, report.StoredSets.Count);
        Assert.Contains(progress, p => p.Stage == PrecompileStage.Portable && p.Kernels is not null);
        Assert.Contains(progress, p => p.Stage == PrecompileStage.DeviceSpecific);
        Assert.Contains(progress, p => p.Stage == PrecompileStage.Writing);

        using var file = new PackageFile(path);
        Assert.Equal(1, file.ArtifactSets.Count(s => s.Tier == ArtifactTiers.Code));
        Assert.Equal(2, file.ArtifactSets.Count(s => s.Tier == ArtifactTiers.Binary));
        // A load on a device with driver 2 sees its own device code and the shared portable code.
        var device = new RecordingArtifactDevice(s_cpu.Value, "2");
        var cache = new CompilationArtifacts(file).For(device)!;
        Assert.True(cache.TryGet("kernel/encode/0", out _));
        Assert.True(cache.TryGet("fake/binary/kernel/encode/0", out _));
        Assert.Single(CompilationArtifacts.Matching(file, device, device.ArtifactTargets[1]));
    }

    /// <summary>A provider that compiles device code without the device (CUDA's cubin-arch, #250) gets the binary tier for a profile too.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(ArtifactTiers.Code)]
    [InlineData(ArtifactTiers.Binary)]
    public async Task ProfilesGetOfflineDeviceCodeWhereTheProviderCompilesIt(string? tier)
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeOfflineCodeProvider(new FakeCodeProvider(s_cpu.Value, ["1"]));
        var options = new PrecompileOptions
        {
            SymbolBounds = Options.SymbolBounds,
            Tiers = tier is null ? null : new HashSet<string>(StringComparer.Ordinal) { tier },
        };

        var report = await PackagePrecompiler.PrecompileAsync(path, provider, Profile("fake", "Remote GPU"), options,
            cancellationToken: TestContext.Current.CancellationToken);

        var result = Assert.Single(report.Devices);
        bool binary = tier != ArtifactTiers.Code;
        Assert.Equal(binary ? 1 : 0, provider.OfflineCalls);
        Assert.NotNull(result.Portable);
        Assert.Equal(binary, result.DeviceCode is not null);
        Assert.Equal(binary ? null : "device code needs the device", result.Note);
        var stored = ModelPackage.ReadArtifactSets(path).Select(s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Kind)).Order(StringComparer.Ordinal);
        string[] expected = tier switch
        {
            null => ["fake-arch", "spirv"],
            ArtifactTiers.Code => ["spirv"],
            _ => ["fake-arch"],
        };
        Assert.Equal(expected, stored);
    }

    [Fact]
    public async Task DevicesAndProfilesOfAbsentDevicesCompileInOneRun()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]);
        var remote = Profile("fake", "Remote GPU");
        var foreign = Profile("other", "Foreign GPU");
        var report = await PackagePrecompiler.PrecompileAsync(path, [provider],
            [new DeviceProfileTarget(provider, remote), new DeviceProfileTarget(provider, foreign)], Options,
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(2, provider.PortableCalls);
        Assert.Equal(1, provider.DeviceCalls);
        Assert.Equal(["Recording GPU 0", "Remote GPU"], report.Devices.Select(d => d.Device));
        var absent = report.Devices[1];
        Assert.NotNull(absent.Portable);
        Assert.Null(absent.DeviceCode);
        Assert.Equal("device code needs the device", absent.Note);
        var skipped = Assert.Single(report.Skipped);
        Assert.Equal("Foreign GPU", skipped.Device);
        Assert.Contains("does not generate code", skipped.Reason, StringComparison.Ordinal);
        // The fake generates the same code for every profile: one portable set, one device set, written in one append.
        Assert.Equal(2, report.StoredSets.Count);
    }

    [Fact]
    public async Task ProfilesAloneRunOnlyThePortableStage()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]);
        var report = await PackagePrecompiler.PrecompileAsync(path, [], [new DeviceProfileTarget(provider, Profile("fake", "Remote GPU"))], Options,
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(0, provider.DeviceCalls);
        Assert.Single(report.Devices);
        Assert.Single(report.StoredSets);
        using var file = new PackageFile(path);
        Assert.Equal(ArtifactTiers.Code, Assert.Single(file.ArtifactSets).Tier);
    }

    [Fact]
    public async Task PrecompilingAgainStoresNothingNew()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]);
        await PackagePrecompiler.PrecompileAsync(path, [provider], Options, cancellationToken: TestContext.Current.CancellationToken);
        long length = new FileInfo(path).Length;

        var again = await PackagePrecompiler.PrecompileAsync(path, [provider], Options, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Empty(again.StoredSets);
        Assert.Equal(2, again.UnchangedSets.Count);
        Assert.Equal(length, new FileInfo(path).Length);
    }

    /// <summary>
    /// A device set whose one key keeps its name while its bytes change (a binary archive, a pipeline cache) is replaced, not reported as
    /// "Already stored", and loads read the new bytes (#736).
    /// </summary>
    [Fact]
    public async Task ADeviceSetWithChangedBytesUnderTheSameKeyIsReplaced()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]) { Archive = [1, 1, 1] };
        await PackagePrecompiler.PrecompileAsync(path, [provider], Options, cancellationToken: TestContext.Current.CancellationToken);

        provider.Archive = [2, 2, 2, 2];
        var log = new List<string>();
        var changed = await PackagePrecompiler.PrecompileAsync(path, [provider], Options with { Log = log.Add },
            cancellationToken: TestContext.Current.CancellationToken);
        var binary = Assert.Single(changed.StoredSets);
        Assert.Contains("tier=binary", binary);
        Assert.Single(changed.UnchangedSets);
        Assert.DoesNotContain(log, line => line.StartsWith("Already stored", StringComparison.Ordinal) && line.Contains("tier=binary"));

        using (var file = new PackageFile(path))
        {
            var device = new RecordingArtifactDevice(s_cpu.Value, "1");
            var target = device.ArtifactTargets.Single(t => t.Tier == ArtifactTiers.Binary);
            var stored = Assert.Single(CompilationArtifacts.Matching(file, device, target));
            Assert.True(stored.Entries.TryGet("fake/binary_archive", out var data));
            Assert.Equal([2, 2, 2, 2], data.ToArray());
            Assert.True(new CompilationArtifacts(file).For(device)!.TryGet("fake/binary_archive", out var loaded));
            Assert.Equal([2, 2, 2, 2], loaded.ToArray());
        }

        // The same bytes again: nothing new to store.
        var again = await PackagePrecompiler.PrecompileAsync(path, [provider], Options, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Empty(again.StoredSets);
        Assert.Equal(2, again.UnchangedSets.Count);
    }

    /// <summary>
    /// Precompiling a package again for other load sizes (another <c>--ctx</c> / <c>--slots</c>: kernels whose macros depend on them)
    /// adds the new kernels to the stored code-tier set with the same descriptor instead of replacing it, so one package serves both sizes
    /// without a kernel compiler (#857). Device code keeps the replace semantics (#736).
    /// </summary>
    [Fact]
    public async Task APortableSetForOtherSizesIsMergedIntoTheStoredSet()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]) { SizeDependentKernels = true };
        var small = Options with { ContextLength = 512 };
        var large = Options with { ContextLength = 4096 };
        await PackagePrecompiler.PrecompileAsync(path, [provider], small, cancellationToken: TestContext.Current.CancellationToken);
        var (smallKeys, smallBinary) = StoredKeys(path);
        Assert.Contains(smallKeys, k => k.EndsWith("/C512", StringComparison.Ordinal));

        var log = new List<string>();
        var second = await PackagePrecompiler.PrecompileAsync(path, [provider], large with { Log = log.Add },
            cancellationToken: TestContext.Current.CancellationToken);
        Assert.Contains(second.StoredSets, s => s.Contains("tier=code", StringComparison.Ordinal));
        Assert.Contains(log, line => line.StartsWith("Stored", StringComparison.Ordinal) && line.Contains("entries of the stored set kept", StringComparison.Ordinal));
        var (keys, binary) = StoredKeys(path);
        // Union: every kernel of the first size is still there, with the second size's.
        Assert.Superset(smallKeys.ToHashSet(), keys.ToHashSet());
        Assert.Contains(keys, k => k.EndsWith("/C4096", StringComparison.Ordinal));
        Assert.Equal(smallKeys.Count + smallKeys.Count(k => k.EndsWith("/C512", StringComparison.Ordinal)), keys.Count);
        // The device set of the second run replaced the first one.
        Assert.DoesNotContain(binary, k => k.EndsWith("/C512", StringComparison.Ordinal));
        Assert.NotEqual(smallBinary, binary);

        // Both sizes are now served by the stored code: the first size again stores no code.
        var third = await PackagePrecompiler.PrecompileAsync(path, [provider], small, cancellationToken: TestContext.Current.CancellationToken);
        Assert.DoesNotContain(third.StoredSets, s => s.Contains("tier=code", StringComparison.Ordinal));
        Assert.Contains(third.UnchangedSets, s => s.Contains("tier=code", StringComparison.Ordinal));
        Assert.Equal(keys, StoredKeys(path).Code);

        static (List<string> Code, List<string> Binary) StoredKeys(string path)
        {
            var sets = ModelPackage.ReadArtifactSets(path);
            var code = Assert.Single(sets, s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Code);
            var binary = Assert.Single(sets, s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Binary);
            return ([.. code.Entries.Keys.Order(StringComparer.Ordinal)], [.. binary.Entries.Keys.Order(StringComparer.Ordinal)]);
        }
    }

    [Fact]
    public async Task CpuStagesAreEmptyAndUnavailableOrFailingProvidersAreSkipped()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var cpu = new CpuProvider();
        Assert.Null(cpu.PortableCodeFormat);
        var request = new PortableCompilationRequest(null, (_, _, _) => throw new InvalidOperationException("the CPU compiles nothing"));
        Assert.True((await cpu.CompilePortableAsync(request, TestContext.Current.CancellationToken)).IsEmpty);
        Assert.True((await cpu.CompileDeviceSpecificAsync(s_cpu.Value, PortableCodeSet.Empty("cpu"), TestContext.Current.CancellationToken)).IsEmpty);

        var failing = new FakeCodeProvider(s_cpu.Value, ["1", "9"]) { FailingDriver = "9" };
        long before = new FileInfo(path).Length;
        var report = await PackagePrecompiler.PrecompileAsync(path, [cpu, new UnavailableFake(), failing], Options,
            cancellationToken: TestContext.Current.CancellationToken);

        var cpuResult = report.Devices.Single(d => d.Provider == "cpu");
        Assert.Null(cpuResult.Portable);
        Assert.Null(cpuResult.DeviceCode);
        Assert.Contains("nothing to precompile", cpuResult.Note);
        Assert.Contains(report.Skipped, s => s.Provider == "missing" && s.Reason.Contains("no driver", StringComparison.Ordinal));
        Assert.Contains(report.Skipped, s => s.Provider == "fake" && s.Device == "Recording GPU 1" && s.Reason.Contains("driver error", StringComparison.Ordinal));
        // Only the device whose compilation failed is a failure (#652); unavailable providers are not.
        var failure = Assert.Single(report.Failures);
        Assert.Equal(("fake", "Recording GPU 1"), (failure.Provider, failure.Device));
        Assert.DoesNotContain(report.Skipped, s => s.Provider == "missing" && s.Failed);
        Assert.Equal(2, report.StoredSets.Count);
        Assert.True(new FileInfo(path).Length > before);
    }

    /// <summary>A device given alone whose compilation fails throws instead of returning a quiet report with nothing stored (#652).</summary>
    [Fact]
    public async Task AFailedDeviceGivenAloneThrows()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var failing = new FakeCodeProvider(s_cpu.Value, ["9"]) { FailingDriver = "9" };
        var progress = new List<PrecompileProgress>();
        long before = new FileInfo(path).Length;

        var error = await Assert.ThrowsAsync<PackagePrecompileException>(() => PackagePrecompiler.PrecompileAsync(path, failing, failing.GetDevices()[0], Options,
            new SyncProgress(progress.Add), TestContext.Current.CancellationToken));

        Assert.Contains("driver error", error.Message, StringComparison.Ordinal);
        Assert.IsType<InvalidOperationException>(error.InnerException);
        Assert.Contains(progress, p => p.Stage == PrecompileStage.Failed);
        Assert.Equal(before, new FileInfo(path).Length);
    }

    /// <summary>The host's storage layout reaches every device the session opens or compiles for (#644), not the process's.</summary>
    [Fact]
    public async Task DevicesKeepTheirCachesInTheGivenStorageLayout()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]);
        var layout = StorageLayout.Create(StorageMode.Custom, Path.Combine(tmp.Path, "storage"), StorageEnvironment.Process);
        var options = new PrecompileOptions { SymbolBounds = Options.SymbolBounds, Storage = layout };
        await PackagePrecompiler.PrecompileAsync(path, [provider], options, cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(2, provider.Options.Count);
        Assert.All(provider.Options, o => Assert.Same(layout, o!.Storage));
    }

    [Fact]
    public async Task CodeTierOnlySkipsTheDeviceStage()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        var provider = new FakeCodeProvider(s_cpu.Value, ["1"]);
        var options = new PrecompileOptions { SymbolBounds = Options.SymbolBounds, Tiers = new HashSet<string> { ArtifactTiers.Code } };
        var report = await PackagePrecompiler.PrecompileAsync(path, [provider], options, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(0, provider.DeviceCalls);
        Assert.Single(report.StoredSets);
    }

    [Fact]
    public void AFailedWriteLeavesThePackageByteForByteUnchanged()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        ModelPackage.AddArtifacts(path, [Set(FakeArtifactDevice.Code(), "kernel/a")]);
        var original = File.ReadAllBytes(path);

        Assert.Throws<IOException>(() => ModelPackage.AddArtifacts(path, FailingSets()));
        Assert.Equal(original, File.ReadAllBytes(path));
    }

    [Fact]
    public void AnInterruptedAppendLeavesTheOldContentReadable()
    {
        using var tmp = new TempDir();
        var path = Package(tmp);
        ModelPackage.AddArtifacts(path, [Set(FakeArtifactDevice.Code(), "kernel/a")]);
        // A crash after writing sections but before the header switched: bytes after the old table, header unchanged.
        using (var stream = new FileStream(path, FileMode.Append))
        {
            stream.Write(Enumerable.Range(0, 4096).Select(i => (byte)(i * 7)).ToArray());
        }

        using (var file = new PackageFile(path))
        {
            var set = Assert.Single(file.ArtifactSets);
            Assert.True(set.Entries.TryGet("kernel/a", out _));
        }

        // The dead bytes do not stop later writes.
        ModelPackage.AddArtifacts(path, [Set(FakeArtifactDevice.Binary(), "fake/b")]);
        using var after = new PackageFile(path);
        Assert.Equal(2, after.ArtifactSets.Count);
    }

    private static string Package(TempDir tmp)
    {
        var path = tmp.File("model.slm");
        ModelPackage.Save(path, ModelDescriptionPackageTests.SpeechDefinition(), []);
        return path;
    }

    private static DeviceProfile Profile(string provider, string name) => new()
    {
        Provider = provider,
        Name = name,
        CodeTarget = "spirv_1_6",
        SubgroupSize = 32,
        MaxSharedMemory = 49152,
    };

    private static CompilationCache Set(IReadOnlyDictionary<string, string> descriptor, string key)
    {
        var set = new CompilationCache(descriptor);
        set.Put(key, new byte[] { 1, 2, 3 });
        return set;
    }

    /// <summary>One set is written, then the write fails (a full disk, a crash of the producer).</summary>
    private static IEnumerable<CompilationCache> FailingSets()
    {
        yield return Set(FakeArtifactDevice.Binary(), "fake/x");
        throw new IOException("disk full");
    }

    private sealed class SyncProgress(Action<PrecompileProgress> handler) : IProgress<PrecompileProgress>
    {
        public void Report(PrecompileProgress value) => handler(value);
    }

    private sealed class UnavailableFake : IExecutionProvider
    {
        public string Name => "missing";

        public string? PortableCodeFormat => "none";

        public ProviderAvailability CheckAvailability() => ProviderAvailability.Unavailable("no driver");

        public IReadOnlyList<DeviceInfo> GetDevices() => [];

        public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null) => throw new NotSupportedException();

        public bool CanCompileFor(DeviceProfile profile) => false;

        public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
            => throw new NotSupportedException();

        public void Dispose()
        {
        }
    }
}
