using System.Globalization;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Cuda;

/// <summary>
/// Native CUDA execution provider for NVIDIA GPUs: the provider-neutral kernel library (Slang) compiled to CUDA C++, then to PTX with the
/// runtime compiler NVRTC, loaded and launched through the CUDA driver API. Needs only the NVIDIA driver: NVRTC and the headers it uses
/// come with the <c>Sharplight.Cuda.Runtime</c> package, and models precompiled for a profile (PTX, plus cubins for a device) load
/// without NVRTC at all. Without the driver, or without a GPU of compute capability 7.5 or later, it reports itself unavailable.
/// </summary>
/// <remarks>The GPU list is process-wide (the driver is initialized once); provider objects are cheap and stateless.</remarks>
public sealed class CudaProvider : IExecutionProvider, IKnownDeviceCatalog, IOfflineDeviceCodeCompiler
{
    /// <summary>
    /// Driver assumed for a known GPU without <see cref="KnownDeviceOptions.Driver"/>: CUDA 13.0 (R580), the oldest that runs the PTX
    /// of the shipped NVRTC (ISA 9.0), so the profile holds only features every supported driver has.
    /// </summary>
    public const string DefaultKnownDriver = "13.0";

    private const int MinimumDriverVersion = 13000;

    private static readonly IReadOnlyList<KnownDevice> s_knownDevices = [.. CudaKnownGpus.All.Select(g => new KnownDevice(ProviderName, g.Id, g.Name,
        string.Create(CultureInfo.InvariantCulture, $"compute capability {g.ComputeCapability / 10}.{g.ComputeCapability % 10}, {g.Multiprocessors} SMs, {g.MemoryGiB} GiB"),
        g.ComputeCapability >= 80 ? [DeviceFeatures.LibraryGemm] : []))];

    /// <summary>The provider name used in <see cref="DeviceInfo.Provider"/> and for <see cref="ExecutionProviderCatalog.TryFind"/>.</summary>
    public const string ProviderName = "cuda";

    private static readonly Lazy<(IReadOnlyList<CudaDeviceProperties> Devices, string? Error)> s_devices = new(Enumerate);
    private readonly bool _includeIntegrated;

    /// <summary>A provider with <paramref name="options"/>.</summary>
    /// <param name="options">Provider options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="InvalidOperationException"><see cref="CudaProviderOptions.RuntimeDirectory"/> or
    /// <see cref="CudaProviderOptions.BlasDirectory"/> differs from the one this process already loaded its libraries with.</exception>
    public CudaProvider(CudaProviderOptions? options = null)
    {
        options ??= new CudaProviderOptions();
        CudaLibraries.Configure(options.RuntimeDirectory, options.BlasDirectory);
        _includeIntegrated = options.IncludeIntegrated;
    }

    /// <inheritdoc />
    public string Name => ProviderName;

    private static unsafe (IReadOnlyList<CudaDeviceProperties> Devices, string? Error) Enumerate()
    {
        CudaLibraries.EnsureResolver();
        try
        {
            int result = CudaApi.cuInit(0);
            if (result == (int)CuResult.NoDevice)
            {
                return ([], "No CUDA device.");
            }

            CudaApi.Check(result, "cuInit");
            int version;
            CudaApi.Check(CudaApi.cuDriverGetVersion(&version), "cuDriverGetVersion");
            int count;
            CudaApi.Check(CudaApi.cuDeviceGetCount(&count), "cuDeviceGetCount");
            var devices = new List<CudaDeviceProperties>(count);
            for (int i = 0; i < count; i++)
            {
                devices.Add(CudaDeviceProperties.Query(i, version));
            }

            return (devices, devices.Count == 0 ? "No CUDA device." : null);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return ([], "NVIDIA driver (CUDA driver API) not found: " + e.Message);
        }
        catch (CudaException e)
        {
            return ([], e.Message);
        }
    }

    private IEnumerable<(CudaDeviceProperties Device, int Index)> Usable()
        => s_devices.Value.Devices.Select((d, i) => (d, i)).Where(x => x.d.Unsupported is null && (_includeIntegrated || !x.d.Integrated));

    /// <inheritdoc />
    public ProviderAvailability CheckAvailability()
    {
        var (devices, error) = s_devices.Value;
        if (error is not null)
        {
            return ProviderAvailability.Unavailable(error);
        }

        int usable = Usable().Count();
        if (usable == 0)
        {
            return ProviderAvailability.Unavailable("No supported CUDA device: " + string.Join("; ", devices.Select(d => $"{d.Name}: {d.Unsupported ?? "integrated GPUs are excluded"}")));
        }

        var nvrtc = NvrtcTranslator.NvrtcVersion;
        string compiler = nvrtc is null ? "no NVRTC (only precompiled kernels load; add Sharplight.Cuda.Runtime)" : $"NVRTC {nvrtc}";
        return ProviderAvailability.Available($"CUDA driver {devices[0].DriverText}, {usable} usable device(s), {compiler}");
    }

    /// <inheritdoc />
    /// <remarks>Devices below compute capability 7.5 are not listed; <see cref="DeviceInfo.Index"/> is the driver's device ordinal.</remarks>
    public IReadOnlyList<DeviceInfo> GetDevices() => [.. Usable().Select(x => x.Device.ToDeviceInfo(x.Index))];

    /// <inheritdoc />
    /// <remarks>
    /// NVML's free memory of the GPU (every process), read without a CUDA context; null where NVML is missing (it ships with the driver).
    /// </remarks>
    public DeviceMemoryInfo? QueryMemory(DeviceInfo device)
    {
        ArgumentNullException.ThrowIfNull(device);
        var devices = s_devices.Value.Devices;
        if (device.Provider != Name || device.Index < 0 || device.Index >= devices.Count)
        {
            return null;
        }

        var properties = devices[device.Index];
        (long Total, long Free)? memory = NvmlApi.MemoryOf(properties.Uuid) is { Total: > 0 } known ? (known.Total, known.Free) : null;
        long? host = properties.Integrated ? HostMemory.Available() : null;
        return Queried(properties.TotalMemory, memory, host, UnifiedMemory.Enabled);
    }

    /// <summary>
    /// The figures of <see cref="QueryMemory"/>: NVML's free memory against the device's total (NVML's total includes what the driver reserves;
    /// the opened device reports cuMemGetInfo's, so that one stays when known). With <paramref name="hostAvailable"/> (an integrated device,
    /// #2869) the host's MemAvailable within the total is <see cref="DeviceMemoryInfo.StableAvailable"/>, as the opened device reports it;
    /// where NVML has no figure for such a device (GB10's NVML may not report memory), the host's figure stands in for the driver's.
    /// Null when nothing is known.
    /// </summary>
    /// <param name="deviceTotal">The device's total memory as listed (cuDeviceTotalMem); 0 when unknown.</param>
    /// <param name="nvml">NVML's total and free bytes; null when unknown.</param>
    /// <param name="hostAvailable">The host's MemAvailable on an integrated device; null otherwise.</param>
    /// <param name="unifiedEnabled">Whether the host figure counts (<see cref="UnifiedMemory.Enabled"/>).</param>
    internal static DeviceMemoryInfo? Queried(long deviceTotal, (long Total, long Free)? nvml, long? hostAvailable, bool unifiedEnabled)
    {
        long total = deviceTotal > 0 ? deviceTotal : nvml?.Total ?? 0;
        long? free = nvml?.Free ?? (unifiedEnabled ? hostAvailable : null);
        if (total <= 0 || free is not { } driverFree)
        {
            return null;
        }

        long usage = Math.Max(0, total - Math.Min(total, driverFree));
        return UnifiedMemory.Apply(new DeviceMemoryInfo(total, total, usage, 0, true), total, 0, hostAvailable, unifiedEnabled);
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentException"><paramref name="device"/> was listed by another provider.</exception>
    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Provider != Name)
        {
            throw new ArgumentException($"Device belongs to provider '{device.Provider}'.");
        }

        return new CudaDevice(s_devices.Value.Devices[device.Index], device, options ?? new DeviceOptions());
    }

    /// <inheritdoc />
    /// <remarks>PTX (<c>ptx</c>) for the profile's compute capability, generated by Slang and NVRTC.</remarks>
    public string? PortableCodeFormat => CudaCodeGenerator.CodeFormat;

    /// <inheritdoc />
    public bool CanCompileFor(DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return profile.Provider == Name && CudaCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out _);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload on a compile-only device of the profile, which lowers every segment and compiles its kernels to PTX exactly as an
    /// opened device with that profile would, without a GPU (NVRTC is needed). The kernels of the model are the entries
    /// <c>kernel/&lt;content hash&gt;</c>.
    /// </remarks>
    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Target is not { } profile)
        {
            return Task.FromResult(PortableCodeSet.Empty(Name));
        }

        if (!CanCompileFor(profile))
        {
            throw new NotSupportedException($"The CUDA provider generates PTX for a compute capability (code target ptx_XY); cannot compile for {profile}.");
        }

        return Task.Factory.StartNew(() =>
        {
            using var device = new CudaProfileDevice(profile, request.DeviceOptions ?? new DeviceOptions());
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            return artifacts.PortableCodeFor(device);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Every profile the provider generates PTX for, unless <see cref="DeviceFeatures.KernelBinaries"/> is disabled in the environment.</remarks>
    bool IOfflineDeviceCodeCompiler.CanCompileDeviceCodeFor(DeviceProfile profile) => CanCompileDeviceCodeFor(profile);

    private bool CanCompileDeviceCodeFor(DeviceProfile profile)
        => CanCompileFor(profile) && !DeviceFeatures.DisabledByEnvironment.Contains(DeviceFeatures.KernelBinaries);

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload once on a compile-only device of the profile whose NVRTC compiles every kernel twice: to PTX for
    /// <c>compute_XY</c> (the portable set, as <see cref="CompilePortableAsync"/>) and to a cubin for the real architecture <c>sm_XY</c>
    /// (kind <c>cubin-arch</c>, entries <c>cubin-arch/&lt;content hash&gt;</c>, matched on the architecture and kernel ABI). Needs NVRTC,
    /// no GPU or driver. PTX stored with the model is reused only where its cubin is stored too. The device code is empty when
    /// <see cref="DeviceFeatures.KernelBinaries"/> is disabled in the request's device options.
    /// </remarks>
    Task<OfflineCodeSets> IOfflineDeviceCodeCompiler.CompileWithDeviceCodeAsync(PortableCompilationRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Target is not { } profile)
        {
            return Task.FromResult(new OfflineCodeSets(PortableCodeSet.Empty(Name), DeviceCodeSet.Empty(Name, "")));
        }

        if (!CanCompileDeviceCodeFor(profile))
        {
            throw new NotSupportedException($"The CUDA provider compiles cubins for a compute capability (code target ptx_XY, kernel binaries enabled); cannot compile for {profile}.");
        }

        var deviceOptions = request.DeviceOptions ?? new DeviceOptions();
        bool binaries = !deviceOptions.DisabledFeatures.Contains(DeviceFeatures.KernelBinaries);
        return Task.Factory.StartNew(() =>
        {
            using var device = new CudaProfileDevice(profile, deviceOptions, archCubins: binaries);
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            var portable = artifacts.PortableCodeFor(device);
            var cubins = device.ArchCubinTarget is { } target ? artifacts.Recorded.FirstOrDefault(s => ArtifactDescriptor.Id(s.Descriptor) == target.Id) : null;
            var deviceCode = cubins is null || cubins.Entries.Count == 0
                ? DeviceCodeSet.Empty(Name, profile.Name)
                : new DeviceCodeSet(Name, profile.Name, cubins.Descriptor, cubins.Entries, cubins.FallbackHits);
            return new OfflineCodeSets(portable, deviceCode);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Links the PTX of every kernel into a cubin for this GPU with the driver's JIT compiler (entries <c>cubin/&lt;content hash&gt;</c>),
    /// which later loads take instead of compiling the PTX. Empty when <see cref="DeviceFeatures.KernelBinaries"/> is disabled for the device.
    /// </remarks>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not CudaDevice cuda)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened CUDA device.", nameof(device));
        }

        return Task.Factory.StartNew(() => cuda.CompileDeviceCode(portable, cancellationToken), cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Kernel by kernel: code in the device's artifact store or stored with the model is not compiled again.</remarks>
    public Task<DeviceCodeStorage> StoreDeviceCodeAsync(IComputeDevice device, PortableCodeSet portable, IArtifactSetStore? stored = null,
        IProgress<LoadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not CudaDevice cuda)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened CUDA device.", nameof(device));
        }

        return Task.Factory.StartNew(() => cuda.StoreDeviceCode(portable, stored, progress, cancellationToken), cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Releases the global sessions of the idle Slang workers (about 190 MB each).</remarks>
    public void TrimCompilers() => SlangWorkerPool.Shared.Trim();

    /// <inheritdoc />
    /// <remarks>The NVIDIA GPU models of <c>CudaKnownGpus</c> (Turing to Blackwell); needs no driver.</remarks>
    public IReadOnlyList<KnownDevice> KnownDevices => s_knownDevices;

    /// <inheritdoc />
    /// <remarks>
    /// Builds the profile the way an opened <see cref="CudaDevice"/> of that model exports it, from the model's compute capability,
    /// SM count and memory and the driver version: the same code target, opt-in shared memory, features (block-scaled FP8 / FP4 on
    /// 12.x need CUDA 12.9; <see cref="DeviceFeatures.LibraryGemm"/> only when <see cref="KnownDeviceOptions.OptionalFeatures"/> says
    /// cuBLASLt is installed), submission budget and <c>compute_units</c>, so its PTX is what the device's loads ask for.
    /// <c>SHARPLIGHT_DISABLE_FEATURES</c> and <c>SHARPLIGHT_CUDA_MAX_SHARED</c> apply as on a live device. Device and driver
    /// identities (UUID, PCI bus) are left out: the profile describes the model.
    /// </remarks>
    public DeviceProfile CreateKnownProfile(string id, KnownDeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(id);
        options ??= new KnownDeviceOptions();
        var gpu = CudaKnownGpus.Find(id)
            ?? throw new ArgumentException($"Unknown CUDA GPU '{id}'; known: {string.Join(", ", CudaKnownGpus.All.Select(g => g.Id))}.", nameof(id));
        string driverText = options.Driver ?? DefaultKnownDriver;
        if (!CudaDeviceProperties.TryParseDriverVersion(driverText, out int driver))
        {
            throw new ArgumentException($"Driver '{driverText}' is not a CUDA version (major.minor, e.g. 13.0).", nameof(options));
        }

        if (driver < MinimumDriverVersion)
        {
            throw new ArgumentException($"CUDA driver {driverText} cannot run the provider's PTX (ISA 9.0 needs CUDA {DefaultKnownDriver} or later).", nameof(options));
        }

        var known = s_knownDevices.First(d => d.Id == gpu.Id);
        foreach (var feature in options.OptionalFeatures)
        {
            if (!known.OptionalFeatures.Contains(feature, StringComparer.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"'{feature}' is not an optional feature of {gpu.Id} (optional: {(known.OptionalFeatures.Count == 0 ? "none" : string.Join(", ", known.OptionalFeatures))}).", nameof(options));
            }
        }

        var properties = CudaDeviceProperties.FromKnown(gpu, driver, options.OptionalFeatures.Contains(DeviceFeatures.LibraryGemm));
        var info = properties.ToDeviceInfo(-1);
        var deviceOptions = new DeviceOptions();
        var capabilities = new Dictionary<string, string>(info.Capabilities)
        {
            ["known_device"] = KnownDevicePrefix + gpu.Id,
        };
        capabilities.Remove("pci_bus_id");
        return CudaCodeGenerator.CreateProfile(info, properties.ComputeCapability, properties.KernelSharedMemory,
            DeviceFeatures.Effective(info.Features, options.DisabledFeatures), deviceOptions.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs),
            deviceOptions.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), capabilities);
    }

    private const string KnownDevicePrefix = ProviderName + ":";

    /// <inheritdoc />
    /// <remarks>Does nothing: the GPU list is process-wide.</remarks>
    public void Dispose()
    {
    }
}
