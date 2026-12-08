using System.Globalization;
using Sharplight.Hip.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Hip;

/// <summary>
/// HIP execution provider for AMD GPUs (first part, #2065): the provider-neutral kernel library (Slang) compiled to CUDA C++ and from
/// there, behind a HIP prelude, to AMD GPU code objects with the runtime compiler hiprtc. It lists the GPUs the HIP runtime sees and
/// compiles models for RDNA architectures (wave32: gfx10, gfx11, gfx12) and CDNA ones (AMD Instinct, wave64: gfx908, gfx90a, gfx942,
/// gfx950) without a GPU (<see cref="CompilePortableAsync"/>, known models in <see cref="KnownDevices"/>); running models on a device follows, so until then it reports itself unavailable and
/// <see cref="OpenDevice"/> throws. AMD GPUs run models on the Vulkan provider meanwhile.
/// </summary>
/// <remarks>The GPU list is process-wide (the runtime is initialized once); provider objects are cheap and stateless.</remarks>
public sealed class HipProvider : IExecutionProvider, IKnownDeviceCatalog
{
    /// <summary>The provider name used in <see cref="DeviceInfo.Provider"/> and for <see cref="ExecutionProviderCatalog.TryFind"/>.</summary>
    public const string ProviderName = "hip";

    private const string KnownDevicePrefix = ProviderName + ":";

    private static readonly Lazy<(IReadOnlyList<HipDeviceProperties> Devices, string? Runtime, string? Error)> s_devices = new(Enumerate);

    private static readonly IReadOnlyList<KnownDevice> s_knownDevices = [.. HipKnownGpus.All.Select(g => new KnownDevice(ProviderName, g.Id, g.Name,
        string.Create(CultureInfo.InvariantCulture, $"{g.Architecture}, {g.ComputeUnits} CUs, {g.MemoryGiB} GiB"), []))];

    /// <summary>A provider with <paramref name="options"/>.</summary>
    /// <param name="options">Provider options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="InvalidOperationException"><see cref="HipProviderOptions.RuntimeDirectory"/> differs from the one this process already loaded the libraries with.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><see cref="HipProviderOptions.CompileProcesses"/> is negative.</exception>
    public HipProvider(HipProviderOptions? options = null)
    {
        HiprtcWorkerPool.Configure(options?.CompileProcesses);
        HipLibraries.Configure(options?.RuntimeDirectory);
    }

    /// <inheritdoc />
    public string Name => ProviderName;

    private static unsafe (IReadOnlyList<HipDeviceProperties> Devices, string? Runtime, string? Error) Enumerate()
    {
        HipLibraries.EnsureResolver();
        try
        {
            int version = 0;
            HipApi.hipRuntimeGetVersion(&version);
            string runtime = HipDeviceProperties.RuntimeVersionText(version);
            int result = HipApi.hipInit(0);
            if (result == HipApi.ErrorNoDevice)
            {
                return ([], runtime, $"HIP runtime {runtime}: no AMD GPU (or no access to /dev/kfd).");
            }

            HipApi.Check(result, "hipInit");
            int count;
            HipApi.Check(HipApi.hipGetDeviceCount(&count), "hipGetDeviceCount");
            var devices = new List<HipDeviceProperties>(count);
            for (int i = 0; i < count; i++)
            {
                devices.Add(HipDeviceProperties.Query(i, version));
            }

            return (devices, runtime, devices.Count == 0 ? $"HIP runtime {runtime}: no AMD GPU." : null);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return ([], null, "HIP runtime (libamdhip64, ROCm / the HIP SDK) not found: " + e.Message);
        }
        catch (HipException e)
        {
            return ([], null, e.Message);
        }
    }

    private static IEnumerable<(HipDeviceProperties Device, int Index)> Usable()
        => s_devices.Value.Devices.Select((d, i) => (d, i)).Where(x => x.d.Unsupported is null);

    /// <inheritdoc />
    /// <remarks>
    /// Unavailable in every case so far (running models follows); the reason names the runtime, the GPUs and hiprtc, so it tells what
    /// the provider would use.
    /// </remarks>
    public ProviderAvailability CheckAvailability()
    {
        var (devices, runtime, error) = s_devices.Value;
        if (error is not null)
        {
            return ProviderAvailability.Unavailable(error);
        }

        string compiler = HiprtcTranslator.HiprtcVersion is { } v ? $"hiprtc {v}" : "no hiprtc";
        string listed = string.Join("; ", devices.Select(d => $"{d.Name} ({d.Architecture}{(d.Unsupported is { } why ? ": " + why : "")})"));
        return ProviderAvailability.Unavailable($"HIP runtime {runtime}, {compiler}, {listed}: the HIP provider compiles models but does not run them yet; use the Vulkan provider on AMD GPUs.");
    }

    /// <inheritdoc />
    /// <remarks>The RDNA and CDNA GPUs the HIP runtime sees (<see cref="DeviceInfo.Index"/> is the HIP device ordinal); empty without the runtime.</remarks>
    public IReadOnlyList<DeviceInfo> GetDevices() => [.. Usable().Select(x => x.Device.ToDeviceInfo(x.Index))];

    /// <inheritdoc />
    /// <exception cref="NotSupportedException">Always: the provider does not run models yet.</exception>
    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Provider != Name)
        {
            throw new ArgumentException($"Device belongs to provider '{device.Provider}'.", nameof(device));
        }

        throw new NotSupportedException($"The HIP provider does not run models yet (#2065); {device.Name} runs them on the Vulkan provider.");
    }

    /// <inheritdoc />
    /// <remarks>An AMD GPU code object per kernel (<c>hsaco</c>) for the profile's architecture, generated by Slang and hiprtc.</remarks>
    public string? PortableCodeFormat => HipCodeGenerator.CodeFormat;

    /// <inheritdoc />
    public bool CanCompileFor(DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return profile.Provider == Name && HipCodeGenerator.TryParseCodeTarget(profile.CodeTarget, out _);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload on a compile-only device of the profile, which lowers every segment and compiles its kernels to code objects
    /// without a GPU (hiprtc is needed). The kernels of the model are the entries <c>kernel/&lt;content hash&gt;</c>.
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
            throw new NotSupportedException($"The HIP provider generates code objects for an RDNA or CDNA architecture (code target hsaco_gfxNNNN); cannot compile for {profile}.");
        }

        return Task.Factory.StartNew(() =>
        {
            using var device = new HipProfileDevice(profile, request.DeviceOptions ?? new DeviceOptions());
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            return artifacts.PortableCodeFor(device);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Empty: the code objects are already the architecture's machine code.</remarks>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        return Task.FromResult(DeviceCodeSet.Empty(Name, device.Info.Name));
    }

    /// <inheritdoc />
    /// <remarks>Releases the global sessions of the idle Slang workers and ends the idle hiprtc worker processes.</remarks>
    public void TrimCompilers()
    {
        SlangWorkerPool.Shared.Trim();
        HiprtcWorkerPool.Shared.Trim();
    }

    /// <inheritdoc />
    /// <remarks>The RDNA 3 / RDNA 4 and AMD Instinct (CDNA) GPU models of <c>HipKnownGpus</c>; needs no runtime.</remarks>
    public IReadOnlyList<KnownDevice> KnownDevices => s_knownDevices;

    /// <inheritdoc />
    /// <remarks>
    /// Builds the profile from the model's architecture, compute units and memory: the code target <c>hsaco_&lt;gfx&gt;</c>, 64 KiB of LDS
    /// per workgroup, 32-lane subgroups (a CDNA profile compiles for 64-lane ones with <see cref="DeviceOptions.SubgroupSize"/> 64 in the
    /// request's device options, #2077) and the provider's features, so its code objects are what the device's loads will ask for.
    /// <see cref="KnownDeviceOptions.Driver"/> is not used (code objects do not depend on the runtime version).
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="id"/> is not a known model, or an optional feature was requested.</exception>
    public DeviceProfile CreateKnownProfile(string id, KnownDeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(id);
        options ??= new KnownDeviceOptions();
        var gpu = HipKnownGpus.Find(id)
            ?? throw new ArgumentException($"Unknown AMD GPU '{id}'; known: {string.Join(", ", HipKnownGpus.All.Select(g => g.Id))}.", nameof(id));
        if (options.OptionalFeatures.Count > 0)
        {
            throw new ArgumentException($"{gpu.Id} has no optional features (requested: {string.Join(", ", options.OptionalFeatures)}).", nameof(options));
        }

        var properties = HipDeviceProperties.FromKnown(gpu);
        var info = properties.ToDeviceInfo(-1);
        var deviceOptions = new DeviceOptions();
        var capabilities = new Dictionary<string, string>(info.Capabilities)
        {
            ["known_device"] = KnownDevicePrefix + gpu.Id,
        };
        capabilities.Remove("pci_bus_id");
        capabilities.Remove("hip_runtime");
        return HipCodeGenerator.CreateProfile(info, properties.Architecture, properties.SharedMemoryPerBlock,
            DeviceFeatures.Effective(info.Features, options.DisabledFeatures), deviceOptions.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs),
            deviceOptions.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), capabilities);
    }

    /// <inheritdoc />
    /// <remarks>Does nothing: the GPU list is process-wide.</remarks>
    public void Dispose()
    {
    }
}
