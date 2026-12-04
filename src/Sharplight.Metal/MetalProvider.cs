using System.Globalization;
using Sharplight.Metal.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Metal;

/// <summary>
/// Native Metal execution provider for Apple GPUs on macOS: the provider-neutral kernel library (Slang) compiled to the Metal Shading
/// Language, launched through a thin Objective-C interop layer, with every buffer in shared storage on unified memory. Requires a
/// Metal 3 GPU (buffer GPU addresses) and macOS 13 or later; elsewhere it reports itself unavailable, and the Vulkan provider
/// (on macOS only with the opt-in Sharplight.Vulkan.MoltenVK package) and the CPU provider remain.
/// </summary>
/// <remarks>
/// The GPU list is process-wide (the <c>MTLDevice</c> objects are singletons of the system); provider objects are cheap and stateless.
/// </remarks>
/// <param name="options">Provider options, or <see langword="null"/> for the defaults.</param>
public sealed class MetalProvider(MetalProviderOptions? options = null) : IExecutionProvider, IKnownDeviceCatalog
{
    /// <summary>The provider name used in <see cref="DeviceInfo.Provider"/> and for <see cref="ExecutionProviderCatalog.TryFind"/>.</summary>
    public const string ProviderName = "metal";

    /// <summary>
    /// macOS version assumed for a known GPU family without <see cref="KnownDeviceOptions.Driver"/>: 13.0, the oldest the provider runs on
    /// (buffer GPU addresses). The code tier does not depend on it; it only fills the profile's <c>os_version</c> and <c>metal4</c>.
    /// </summary>
    public const string DefaultKnownDriver = "13.0";

    private const string KnownDevicePrefix = ProviderName + ":";

    private static readonly IReadOnlyList<KnownDevice> s_knownDevices = [.. MetalKnownFamilies.All.Select(f => new KnownDevice(ProviderName, f.Id,
        MetalDeviceProperties.FromKnown(f, new Version(13, 0)).Name,
        string.Create(CultureInfo.InvariantCulture, $"MTLGPUFamilyApple{f.Generation}: SIMD width {MetalCodeGenerator.SimdWidth}, 32 KB threadgroup memory, simdgroup_matrix 8x8"),
        []))];

    private static readonly Lazy<(IReadOnlyList<MetalDeviceProperties> Devices, string? Error)> s_devices = new(Enumerate);
    private readonly bool _includeDiscrete = (options ?? new MetalProviderOptions()).IncludeDiscrete;

    /// <inheritdoc />
    public string Name => ProviderName;

    private static (IReadOnlyList<MetalDeviceProperties> Devices, string? Error) Enumerate()
    {
        if (!OperatingSystem.IsMacOS())
        {
            return ([], "Metal is only available on macOS.");
        }

        try
        {
            System.Runtime.InteropServices.NativeLibrary.Load(MetalFramework.FoundationLibrary);
            using var pool = AutoreleasePool.Push();
            nint array = MetalFramework.CopyAllDevices();
            var devices = new List<MetalDeviceProperties>();
            if (array != 0)
            {
                ulong count = ObjCRuntime.SendUInt64(array, Selectors.Count);
                for (ulong i = 0; i < count; i++)
                {
                    nint device = ObjCRuntime.SendIndex(array, Selectors.ObjectAtIndex, (nuint)i);
                    ObjCRuntime.Send(device, Selectors.Retain);
                    devices.Add(MetalDeviceProperties.Query(device));
                }

                Foundation.Release(array);
            }

            return (devices, devices.Count == 0 ? "No Metal device." : null);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return ([], "Metal framework not available: " + e.Message);
        }
    }

    private IEnumerable<(MetalDeviceProperties Device, int Index)> Usable()
        => s_devices.Value.Devices.Select((d, i) => (d, i)).Where(x => x.d.MissingFeatures.Count == 0 && (_includeDiscrete || x.d.UnifiedMemory));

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
            return ProviderAvailability.Unavailable("No Metal device with the required features: " +
                string.Join("; ", devices.Select(d => $"{d.Name}: {(d.MissingFeatures.Count > 0 ? "missing " + string.Join(", ", d.MissingFeatures) : "no unified memory")}")));
        }

        return ProviderAvailability.Available($"Metal, {usable} usable device(s)");
    }

    /// <inheritdoc />
    /// <remarks>Devices lacking a required feature are not listed; <see cref="DeviceInfo.Index"/> is the position in <c>MTLCopyAllDevices</c>.</remarks>
    public IReadOnlyList<DeviceInfo> GetDevices() => [.. Usable().Select(x => x.Device.ToDeviceInfo(x.Index))];

    /// <inheritdoc />
    /// <remarks>
    /// Asks the system's <c>MTLDevice</c> (a process-wide singleton the provider already holds; no command queue, no allocation): the total is
    /// its <c>recommendedMaxWorkingSetSize</c>, as for an opened device, and what is available the smaller of that less this process's
    /// <c>currentAllocatedSize</c> on the GPU and the host's free, inactive and purgeable memory (the Mach virtual memory statistics, as
    /// <c>vm_stat</c> shows them): on unified memory other applications' use takes from the GPU's share too. Null when the host figure is unknown.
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
        if (properties.WorkingSetBytes <= 0 || Cpu.MacMemory.Available() is not { } host)
        {
            return null;
        }

        long allocated = (long)ObjCRuntime.SendUInt64(properties.Handle, Selectors.CurrentAllocatedSize);
        return Memory(properties.WorkingSetBytes, allocated, host);
    }

    /// <summary>
    /// The figures of <see cref="QueryMemory"/> from the working set, this process's GPU allocations and the host's available memory;
    /// <see cref="DeviceMemoryInfo.StableAvailable"/> is the working set less the allocations, without the host bound (#1263).
    /// </summary>
    internal static DeviceMemoryInfo Memory(long workingSet, long allocated, long hostAvailable)
    {
        long stable = Math.Clamp(workingSet - Math.Max(0, allocated), 0, workingSet);
        long available = Math.Clamp(Math.Min(stable, hostAvailable), 0, workingSet);
        return new DeviceMemoryInfo(workingSet, workingSet, workingSet - available, 0, true) { StableAvailable = stable };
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

        return new MetalDevice(s_devices.Value.Devices[device.Index], device, options ?? new DeviceOptions());
    }

    /// <inheritdoc />
    /// <remarks>Metal Shading Language source (<c>metal</c>), generated by Slang.</remarks>
    public string? PortableCodeFormat => MetalCodeGenerator.CodeTarget;

    /// <inheritdoc />
    public bool CanCompileFor(DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return profile.Provider == Name && profile.CodeTarget == MetalCodeGenerator.CodeTarget;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload on a compile-only device of the profile, which lowers every segment and compiles its kernels to MSL exactly as an
    /// opened device with that profile would, on any operating system. The kernels of the model are the entries <c>kernel/&lt;content hash&gt;</c>.
    /// Where Apple's Metal toolchain is installed (Xcode, or <c>xcodebuild -downloadComponent MetalToolchain</c>; see <see cref="MetalToolchain"/>),
    /// each kernel also gets its metallib (<c>metallib/&lt;content hash&gt;</c>, built in parallel), from which loads create the kernel's
    /// library without compiling its MSL; metallibs stored with the model are reused. Elsewhere (Linux, Macs without the toolchain) the set
    /// holds the MSL only.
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
            throw new NotSupportedException($"The Metal provider generates {MetalCodeGenerator.CodeTarget} code; cannot compile for {profile}.");
        }

        return Task.Factory.StartNew(() =>
        {
            using var device = new MetalProfileDevice(profile, request.DeviceOptions ?? new DeviceOptions());
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            return AddMetallibs(device, artifacts.PortableCodeFor(device), request.Stored, cancellationToken);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Adds a metallib per kernel (<c>metallib/&lt;content hash&gt;</c>) to the MSL a load recorded, as <see cref="CompilePortableAsync"/> does:
    /// those stored with the model are reused, the others are built where Apple's Metal toolchain is installed (in parallel). Without the
    /// toolchain only stored metallibs are added. Metallibs are GPU-independent, so <paramref name="device"/> only selects the stored sets.
    /// </remarks>
    Task<PortableCodeSet> IExecutionProvider.CompletePortableCodeAsync(IComputeDevice device, PortableCodeSet portable, IArtifactSetStore? stored,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (portable.IsEmpty || portable.Provider != Name)
        {
            return Task.FromResult(portable);
        }

        return Task.Factory.StartNew(() => AddMetallibs(device, portable, stored, cancellationToken), cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    private static PortableCodeSet AddMetallibs(IComputeDevice device, PortableCodeSet portable, IArtifactSetStore? store, CancellationToken cancellationToken)
    {
        var codeTarget = device.ArtifactTargets.FirstOrDefault(t => t.Tier == ArtifactTiers.Code);
        var stored = store is not null && codeTarget is not null ? CompilationArtifacts.Matching(store, codeTarget) : [];
        var toolchain = MetalToolchain.Default;
        if (toolchain is null && DiagnosticSwitches.LoadTiming)
        {
            Console.Error.WriteLine($"[mtl] portable stage without metallibs: {MetalToolchain.MissingReason}");
        }

        return MetalLibraries.AddTo(portable, key => Lookup(stored, key), toolchain is null ? null : toolchain.Compile, Console.Error.WriteLine, cancellationToken);
    }

    private static ReadOnlyMemory<byte>? Lookup(IReadOnlyList<StoredArtifactSet> sets, string key)
    {
        foreach (var set in sets)
        {
            if (set.Entries.TryGet(key, out var data))
            {
                return data;
            }
        }

        return null;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Compiles the pipeline of every kernel into one <c>MTLBinaryArchive</c> (entry <c>metal/binary_archive</c>): GPU machine code for this
    /// GPU architecture and OS build, which later loads pass to pipeline creation so that Metal skips its backend compiler. The kernels'
    /// libraries (from their metallibs where <paramref name="portable"/> has them) and pipelines are compiled in parallel first; adding them
    /// to the archive, which is not thread-safe, then finds them in Metal's compiler cache. Empty when
    /// <see cref="DeviceFeatures.KernelBinaries"/> is disabled for the device.
    /// </remarks>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not MetalDevice metal)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened Metal device.", nameof(device));
        }

        return Task.Factory.StartNew(() => metal.CompileDeviceCode(portable, cancellationToken), cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Merges the pipelines into the device's archive in the artifact store (#655), next to those of other models.</remarks>
    public Task<DeviceCodeStorage> StoreDeviceCodeAsync(IComputeDevice device, PortableCodeSet portable, IArtifactSetStore? stored = null,
        IProgress<LoadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not MetalDevice metal)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened Metal device.", nameof(device));
        }

        return Task.Factory.StartNew(() => metal.StoreDeviceCode(portable, progress, cancellationToken), cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Releases the global sessions of the idle Slang workers (about 190 MB each).</remarks>
    public void TrimCompilers() => SlangWorkerPool.Shared.Trim();

    /// <inheritdoc />
    /// <remarks>The Apple-silicon GPU families (<c>apple7</c> = M1 to <c>apple10</c> = M5 / M6); needs no Mac.</remarks>
    public IReadOnlyList<KnownDevice> KnownDevices => s_knownDevices;

    /// <inheritdoc />
    /// <remarks>
    /// The profile a Mac of the family exports, as far as code generation reads it: SIMD width 32, 32 KB of threadgroup memory and the
    /// features of <c>MetalDeviceProperties.Features</c> (the same on every listed family, so MSL and metallibs precompiled for one serve
    /// every Apple-silicon Mac), with the live device's submission budget and workgroup hint. <see cref="KnownDeviceOptions.Driver"/> is the
    /// target's macOS version (major[.minor[.patch]], at least 13; default <see cref="DefaultKnownDriver"/>); it only fills
    /// <c>os_version</c> and <c>metal4</c>. Memory, buffer limit, GPU architecture and registry id differ per chip and are left out: the
    /// device stage (<c>MTLBinaryArchive</c>) is GPU machine code and needs the Mac. No family has optional features.
    /// </remarks>
    public DeviceProfile CreateKnownProfile(string id, KnownDeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(id);
        options ??= new KnownDeviceOptions();
        var family = MetalKnownFamilies.Find(id)
            ?? throw new ArgumentException($"Unknown Apple GPU family '{id}'; known: {string.Join(", ", MetalKnownFamilies.All.Select(f => f.Id))}.", nameof(id));
        string driverText = options.Driver ?? DefaultKnownDriver;
        if (!TryParseOsVersion(driverText, out var os))
        {
            throw new ArgumentException($"Driver '{driverText}' is not a macOS version (major[.minor[.patch]], e.g. 15.3).", nameof(options));
        }

        if (os.Major < 13)
        {
            throw new ArgumentException($"macOS {driverText} cannot run the Metal provider (it needs macOS 13 or later).", nameof(options));
        }

        if (options.OptionalFeatures.FirstOrDefault() is { } optional)
        {
            throw new ArgumentException($"'{optional}' is not an optional feature of {family.Id} (optional: none).", nameof(options));
        }

        var properties = MetalDeviceProperties.FromKnown(family, os);
        var info = properties.ToDeviceInfo(-1);
        var deviceOptions = new DeviceOptions();
        var capabilities = new Dictionary<string, string>(info.Capabilities)
        {
            ["known_device"] = KnownDevicePrefix + family.Id,
            ["os_version"] = info.Driver,
        };
        capabilities.Remove("architecture");
        capabilities.Remove("max_buffer_bytes");
        return MetalCodeGenerator.CreateProfile(info, properties.MaxSharedMemory, DeviceFeatures.Effective(info.Features, options.DisabledFeatures),
            deviceOptions.ResolveSubmissionBudgetMs(info.SubmissionBudgetMs), deviceOptions.ResolveConcurrentWorkgroups(info.ConcurrentWorkgroups), capabilities);
    }

    private static bool TryParseOsVersion(string text, out Version version)
    {
        string normalized = text.Trim();
        if (int.TryParse(normalized, NumberStyles.None, CultureInfo.InvariantCulture, out int major))
        {
            normalized = major.ToString(CultureInfo.InvariantCulture) + ".0";
        }

        if (Version.TryParse(normalized, out var parsed) && parsed.Major >= 0 && parsed.Revision < 0)
        {
            version = parsed;
            return true;
        }

        version = new Version();
        return false;
    }

    /// <inheritdoc />
    /// <remarks>Does nothing: the GPU list is process-wide.</remarks>
    public void Dispose()
    {
    }
}
