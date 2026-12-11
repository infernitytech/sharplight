using Sharplight.Runtime;
using Sharplight.Shaders;
using Vortice.Vulkan;

namespace Sharplight.Vulkan;

/// <summary>
/// Vulkan compute execution provider. Requires Vulkan 1.2+ with buffer device addresses,
/// 8/16-bit storage and 64-bit integers (kernels address memory through raw pointers).
/// </summary>
/// <remarks>
/// The Vulkan instance (loader, layers, physical-device enumeration) is process-wide state: it is created on the first provider call
/// and lives until the process exits, because devices opened by any provider instance (and the pipeline caches and memory allocators
/// behind them) are shared across models and must outlive the provider objects, and because creating and destroying instances
/// repeatedly is slow and leaks driver memory on several drivers. Provider objects themselves are cheap and stateless. The other
/// process-wide piece is a safety net: devices still open at process exit are disposed on <see cref="AppDomain.ProcessExit"/> before
/// the driver's own teardown (which can crash against live devices); disposing devices normally stays the owner's job.
/// </remarks>
public sealed unsafe class VulkanProvider : IExecutionProvider, IKnownDeviceCatalog
{
    /// <summary>The provider name used in <see cref="DeviceInfo.Provider"/> and for <see cref="ExecutionProviderCatalog.TryFind"/>.</summary>
    public const string ProviderName = "vulkan";

    private static readonly IReadOnlyList<KnownDevice> s_knownDevices = [.. VulkanMobileProfiles.All.Select(c => new KnownDevice(ProviderName, c.Id, c.Name,
        $"{c.Vendor} class, subgroup {c.SubgroupSize} ({c.SubgroupRange}), {c.MaxSharedMemory / 1024} KiB shared, no matrix units", VulkanMobileProfiles.OptionalFeatures))];

    private static readonly Lock s_lock = new();
    private static VulkanInstance? s_instance;
    private static string? s_initError;
    private readonly bool _enableValidation;
    private readonly bool _includeIntegrated;
    private readonly IReadOnlySet<int>? _visibleDevices;

    /// <summary>A provider with <paramref name="options"/>.</summary>
    /// <param name="options">Provider options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="InvalidOperationException"><see cref="VulkanProviderOptions.LibraryPath"/> differs from the library this process already loaded.</exception>
    public VulkanProvider(VulkanProviderOptions? options = null)
    {
        options ??= new VulkanProviderOptions();
        VulkanLibrary.Configure(options.LibraryPath);
        _enableValidation = options.EnableValidation || DiagnosticSwitches.Validation;
        _includeIntegrated = options.IncludeIntegrated;
        _visibleDevices = options.VisibleDevices is { } visible ? new HashSet<int>(visible) : DiagnosticSwitches.VisibleDevices;
    }

    /// <inheritdoc />
    public string Name => ProviderName;

    internal VulkanInstance Instance => GetOrCreateInstance(_enableValidation);

    private static VulkanInstance GetOrCreateInstance(bool enableValidation)
    {
        lock (s_lock)
        {
            if (s_instance is not null)
            {
                return s_instance;
            }

            if (s_initError is not null)
            {
                throw new InvalidOperationException(s_initError);
            }

            try
            {
                return s_instance = new VulkanInstance(enableValidation);
            }
            catch (Exception e)
            {
                s_initError = e.Message;
                throw;
            }
        }
    }

    /// <summary>Whether <see cref="VulkanProviderOptions.IncludeIntegrated"/> lets the provider list <paramref name="device"/>.</summary>
    private bool Listed(PhysicalDeviceInfo device)
        => _includeIntegrated || device.Type is not (VkPhysicalDeviceType.IntegratedGpu or VkPhysicalDeviceType.Cpu);

    /// <inheritdoc />
    public ProviderAvailability CheckAvailability()
    {
        try
        {
            var inst = Instance;
            var visible = _visibleDevices;
            var usable = inst.PhysicalDevices.Where((p, i) => p.MissingFeatures.Count == 0 && (visible is null || visible.Contains(i)) && Listed(p)).ToList();
            if (usable.Count == 0)
            {
                return ProviderAvailability.Unavailable("No Vulkan device with the required features: " +
                    string.Join("; ", inst.PhysicalDevices.Select(p => $"{p.Name}: missing {string.Join(", ", p.MissingFeatures)}")));
            }

            // Still available without Slang (Android, #798): precompiled packages run, anything else fails with a clear error per kernel.
            string compiler = KernelCompiler.UnavailableReason is { } reason
                ? $"; no kernel compiler ({reason}): runs precompiled kernels only (sharplight-convert precompile --profile vulkan:android-*)"
                : "";
            return ProviderAvailability.Available($"Vulkan {inst.ApiVersion}, {usable.Count} usable device(s){compiler}");
        }
        catch (Exception e)
        {
            return ProviderAvailability.Unavailable("Vulkan loader/driver not available: " + e.Message);
        }
    }

    /// <inheritdoc />
    /// <remarks>
    /// Devices lacking a required feature are not listed; their index in <see cref="DeviceInfo.Index"/> still refers to the
    /// Vulkan enumeration order. <see cref="VulkanProviderOptions.VisibleDevices"/> (else <c>SHARPLIGHT_VK_DEVICES=1,2</c>) lists only the
    /// devices with those enumeration indices, which pins a process to some GPUs of a multi-GPU machine;
    /// <see cref="VulkanProviderOptions.IncludeIntegrated"/> = false leaves out integrated GPUs and CPU implementations.
    /// </remarks>
    public IReadOnlyList<DeviceInfo> GetDevices()
    {
        var inst = Instance;
        var visible = _visibleDevices;
        var list = new List<DeviceInfo>();
        for (int i = 0; i < inst.PhysicalDevices.Count; i++)
        {
            var p = inst.PhysicalDevices[i];
            if (p.MissingFeatures.Count > 0 || (visible is not null && !visible.Contains(i)) || !Listed(p))
            {
                continue;
            }

            list.Add(p.ToDeviceInfo(i));
        }
        return list;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The largest device-local heap's VK_EXT_memory_budget figures (what the driver lets this process use, other processes taken off);
    /// null without the extension. The query needs only the physical device, no logical device.
    /// </remarks>
    public DeviceMemoryInfo? QueryMemory(DeviceInfo device)
    {
        ArgumentNullException.ThrowIfNull(device);
        if (device.Provider != Name)
        {
            return null;
        }

        var inst = Instance;
        if (device.Index < 0 || device.Index >= inst.PhysicalDevices.Count)
        {
            return null;
        }

        var phys = inst.PhysicalDevices[device.Index];
        if (!phys.MemoryBudgetExt || phys.DeviceLocalBytes <= 0)
        {
            return null;
        }

        var bp = new VkPhysicalDeviceMemoryBudgetPropertiesEXT();
        var mp = new VkPhysicalDeviceMemoryProperties2 { pNext = &bp };
        inst.Api.vkGetPhysicalDeviceMemoryProperties2(phys.Handle, &mp);
        long budget = (long)bp.heapBudget[phys.DeviceLocalHeap];
        long usage = (long)bp.heapUsage[phys.DeviceLocalHeap];
        if (budget <= 0)
        {
            return null;
        }

        long total = phys.DeviceLocalBytes;
        var info = new DeviceMemoryInfo(total, Math.Min(total, budget), Math.Min(total, usage), 0, true);
        // An integrated GPU: the host's MemAvailable within the heap, as the opened device reports it (#2869).
        return phys.Type == VkPhysicalDeviceType.IntegratedGpu ? UnifiedMemory.Apply(info, total) : info;
    }

    /// <inheritdoc />
    /// <exception cref="ArgumentException"><paramref name="device"/> was listed by another provider.</exception>
    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null)
    {
        if (device.Provider != Name)
        {
            throw new ArgumentException($"Device belongs to provider '{device.Provider}'.");
        }

        var opened = new VulkanDevice(Instance, Instance.PhysicalDevices[device.Index], device, options ?? new DeviceOptions());
        VulkanShutdown.Track(opened);
        return opened;
    }

    /// <inheritdoc />
    /// <remarks>SPIR-V (<c>spirv_1_6</c>), generated by Slang.</remarks>
    public string? PortableCodeFormat => SpirvCodeGenerator.CodeTarget;

    /// <inheritdoc />
    /// <remarks>Vulkan profiles target SPIR-V (<see cref="DeviceProfile.CodeTarget"/> <c>spirv_1_6</c>).</remarks>
    public bool CanCompileFor(DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return profile.Provider == Name && profile.CodeTarget == SpirvCodeGenerator.CodeTarget;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Runs the workload on a compile-only device of the profile, which lowers every segment and compiles its kernels to SPIR-V exactly
    /// as an opened device with that profile would (the same kernels, cache keys and code-tier descriptor), without loading the Vulkan
    /// driver. The kernels of the model are the entries <c>kernel/&lt;content hash&gt;</c>.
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
            throw new NotSupportedException($"The Vulkan provider generates {SpirvCodeGenerator.CodeTarget} code; cannot compile for {profile}.");
        }

        return Task.Factory.StartNew(() =>
        {
            using var device = new VulkanProfileDevice(profile, request.DeviceOptions ?? new DeviceOptions());
            var artifacts = new CompilationArtifacts(request.Stored);
            request.Workload(device, artifacts, cancellationToken);
            return artifacts.PortableCodeFor(device);
        }, cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Creates the pipeline of every kernel and returns what the driver compiled: kernel binaries (VK_KHR_pipeline_binary, entries
    /// <c>vulkan/pipeline_binary/&lt;kernel hash&gt;</c>, each validated by its pipeline key and checksums when loaded) when the device
    /// has <see cref="DeviceFeatures.KernelBinaries"/> enabled, else one driver pipeline cache holding exactly these pipelines
    /// (<c>vulkan/pipeline_cache</c>, validated by its header when loaded).
    /// </remarks>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not VulkanDevice vulkan)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened Vulkan device.", nameof(device));
        }

        return Task.Factory.StartNew(() => vulkan.CompileDeviceCode(portable, cancellationToken), cancellationToken, TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Kernel by kernel: code in the device's artifact store or stored with the model is not compiled again.</remarks>
    public Task<DeviceCodeStorage> StoreDeviceCodeAsync(IComputeDevice device, PortableCodeSet portable, IArtifactSetStore? stored = null,
        IProgress<LoadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        if (device is not VulkanDevice vulkan)
        {
            throw new ArgumentException($"Device {device.Info} is not an opened Vulkan device.", nameof(device));
        }

        return Task.Factory.StartNew(() => vulkan.StoreDeviceCode(portable, stored, progress, cancellationToken), cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default);
    }

    /// <inheritdoc />
    /// <remarks>Releases the global sessions of the idle Slang workers (about 190 MB each).</remarks>
    public void TrimCompilers() => SlangWorkerPool.Shared.Trim();

    /// <inheritdoc />
    /// <remarks>
    /// The Android GPU capability classes of <see cref="VulkanMobileProfiles"/> (Adreno, Mali, Xclipse, PowerVR; #710). Desktop GPUs are
    /// not listed: their code depends on what the installed driver reports, so export their profiles from a real device.
    /// </remarks>
    public IReadOnlyList<KnownDevice> KnownDevices => s_knownDevices;

    /// <inheritdoc />
    /// <remarks>
    /// Builds the class's profile: SPIR-V, the class's subgroup size, shared memory and workgroup limit, no matrix units, no
    /// cross-workgroup hand-offs, and <see cref="DeviceFeatures.SubgroupOps"/> plus the optional features named
    /// (<see cref="DeviceFeatures.Float16"/>, <see cref="DeviceFeatures.IntDot"/>, <see cref="DeviceFeatures.SubgroupSizeControl"/>).
    /// <see cref="KnownDeviceOptions.Driver"/> is ignored (the classes span many drivers). <c>SHARPLIGHT_DISABLE_FEATURES</c> applies as on a live device.
    /// </remarks>
    public DeviceProfile CreateKnownProfile(string id, KnownDeviceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(id);
        options ??= new KnownDeviceOptions();
        var mobile = VulkanMobileProfiles.Find(id)
            ?? throw new ArgumentException($"Unknown Vulkan device class '{id}'; known: {string.Join(", ", VulkanMobileProfiles.All.Select(c => c.Id))}.", nameof(id));
        foreach (var feature in options.OptionalFeatures)
        {
            if (!VulkanMobileProfiles.OptionalFeatures.Contains(feature, StringComparer.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"'{feature}' is not an optional feature of {mobile.Id} (optional: {string.Join(", ", VulkanMobileProfiles.OptionalFeatures)}).", nameof(options));
            }
        }

        return VulkanMobileProfiles.CreateProfile(mobile, options.OptionalFeatures, options.DisabledFeatures);
    }

    /// <inheritdoc />
    /// <remarks>Does nothing: the Vulkan instance is process-wide and lives until exit.</remarks>
    public void Dispose()
    {
    }
}
