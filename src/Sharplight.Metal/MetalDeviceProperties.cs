using System.Globalization;
using Sharplight.Metal.Interop;
using Sharplight.Runtime;

namespace Sharplight.Metal;

/// <summary>What one Metal GPU reports: identity, memory, limits and the GPU families its features derive from.</summary>
internal sealed class MetalDeviceProperties
{
    /// <summary>Threadgroup memory the kernels are specialized for at most (the Apple GPUs have 32 KB).</summary>
    private const long MaxKernelSharedMemory = 32768;

    /// <summary><see cref="DeviceInfo.ConcurrentWorkgroups"/> of the Apple GPUs (sized like integrated GPUs, see docs/macos.md).</summary>
    private const int SmallDeviceWorkgroups = 64;

    /// <summary>Capability (and device profile property) holding <see cref="GpuCores"/>.</summary>
    public const string GpuCoresCapability = "gpu_cores";

    /// <summary>
    /// <see cref="DeviceInfo.PreferredPrefillRows"/> of the Apple GPUs on unified memory (#1262): the rows per pass where prefill per token
    /// peaks, so the automatic rows per pass do not take activations from the RAM the system shares for no gain. Apple M6, 2048-token prompt
    /// in passes of 512 / 1024 / 2048 rows (docs/benchmarks.md §365): Llama-3.2-3B 1760 / 1747 / 1587 tok/s, Qwen3-4B 1256 / 1245 / 1189,
    /// Llama-3.1-8B 722 / 717 / 675, Gemma 4 12B QAT Q4_0 553 / 539 / 455 (peak footprint 1192 / 1358 / 1610 MiB); only Gemma 3 1B gains
    /// (5633 / 6021 / 6060). The customer's M1 Pro measured the same (Gemma 4 12B pp2048 slower per token than pp512).
    /// </summary>
    internal const int UnifiedMemoryPrefillRows = 512;

    /// <summary><see cref="DeviceInfo.PreferredPrefillRows"/> of a Metal device of <paramref name="kind"/>: <see cref="UnifiedMemoryPrefillRows"/> on unified memory, else no preference.</summary>
    internal static int PreferredPrefillRowsOf(DeviceKind kind) => kind == DeviceKind.IntegratedGpu ? UnifiedMemoryPrefillRows : 0;

    /// <summary>
    /// <see cref="DeviceInfo.PlacementReserveBytes"/> of the Apple GPUs on unified memory (#1297): 512 MiB instead of the 1 GiB default. The
    /// budget is already the system's headroom figure (<c>recommendedMaxWorkingSetSize</c>, 12,124 MiB of the M6's 16 GB), and Metal has no
    /// library workspaces: Qwen3.8-27B UD-IQ3_XXS at a 16K context holds 202 MiB beyond its weights and state with 512-row passes and 739 MiB
    /// with 2048-row passes, whose arena beyond the reserve's 256 MiB the planner counts (docs/benchmarks.md §388). With 1 GiB that model did
    /// not load at 16K, which llama.cpp runs.
    /// </summary>
    internal const long UnifiedMemoryReserveBytes = 512L << 20;

    /// <summary><see cref="DeviceInfo.PlacementReserveBytes"/> of a Metal device of <paramref name="kind"/>: <see cref="UnifiedMemoryReserveBytes"/> on unified memory, else no estimate.</summary>
    internal static long PlacementReserveBytesOf(DeviceKind kind) => kind == DeviceKind.IntegratedGpu ? UnifiedMemoryReserveBytes : 0;

    private MetalDeviceProperties()
    {
    }

    /// <summary>The <c>MTLDevice</c> (retained by the provider for the process lifetime).</summary>
    public nint Handle { get; private init; }

    public string Name { get; private init; } = "";

    /// <summary>
    /// The GPU architecture (<c>MTLDevice.architecture.name</c>, macOS 14+, e.g. <c>applegpu_g13s</c> for the M1 Pro), the class of GPUs
    /// that run the same machine code; null where the OS does not report it.
    /// </summary>
    public string? Architecture { get; private init; }

    /// <summary>The IORegistry id: stable for a GPU while the machine runs.</summary>
    public ulong RegistryId { get; private init; }

    public bool UnifiedMemory { get; private init; }

    /// <summary>
    /// GPU cores (the <c>gpu-core-count</c> of the device's IORegistry entry; Metal itself does not report it), 0 when unknown. Sizes the
    /// key ranges of the decode attention (<see cref="Sharplight.Shaders.Lowering.LoweringOptions.GpuCores"/>).
    /// </summary>
    public int GpuCores { get; private init; }

    /// <summary>Memory the GPU should use at most without hurting performance (<c>recommendedMaxWorkingSetSize</c>).</summary>
    public long WorkingSetBytes { get; private init; }

    public long MaxBufferBytes { get; private init; }

    public long MaxSharedMemory { get; private init; }

    public long MaxThreadsPerThreadgroup { get; private init; }

    /// <summary>Highest <c>MTLGPUFamilyApple*</c> generation the GPU supports (7 = M1), 0 for none.</summary>
    public int AppleFamily { get; private init; }

    /// <summary>Supports <c>MTLGPUFamilyMetal3</c>.</summary>
    public bool Metal3 { get; private init; }

    /// <summary>Supports <c>MTLGPUFamilyMac2</c>.</summary>
    public bool Mac2 { get; private init; }

    /// <summary><c>argumentBuffersSupport</c>: 0 = tier 1, 1 = tier 2 (required).</summary>
    public ulong ArgumentBuffersTier { get; private init; }

    public bool Metal4 { get; private init; }

    /// <summary>Compiles MSL 3.2 (macOS 15 on): coherent device memory and device-scope fences (<see cref="DeviceFeatures.CoherentDeviceMemory"/>).</summary>
    public bool CoherentDeviceMemory { get; private init; }

    /// <summary>Offers Metal 4 tensor operations on matrix units (<see cref="DeviceFeatures.MatrixTensorOps"/>, <see cref="MetalTensorOps"/>).</summary>
    public bool TensorOps { get; private init; }

    /// <summary>Required capabilities the GPU lacks (the device is not listed when non-empty).</summary>
    public IReadOnlyList<string> MissingFeatures { get; private init; } = [];

    /// <summary>The OS version of a target machine for properties built from a known family (<see cref="FromKnown"/>), null for a queried GPU.</summary>
    public string? KnownOsVersion { get; private init; }

    /// <summary>
    /// The properties a Mac of GPU family <paramref name="family"/> reports on macOS <paramref name="osVersion"/>, for the profile of a GPU
    /// that is not present (<see cref="MetalProvider.CreateKnownProfile"/>). The limits code generation reads are the same on every Apple GPU
    /// (32 KB threadgroup memory, 1024 threads per threadgroup, Metal 3, argument buffers tier 2, unified memory); memory, buffer limit and
    /// architecture differ per chip and are left unknown.
    /// </summary>
    public static MetalDeviceProperties FromKnown(MetalKnownFamily family, Version osVersion) => new()
    {
        Name = $"Apple GPU family {family.Generation} ({family.Chips})",
        UnifiedMemory = true,
        MaxSharedMemory = MaxKernelSharedMemory,
        MaxThreadsPerThreadgroup = 1024,
        AppleFamily = family.Generation,
        Metal3 = true,
        Mac2 = true,
        ArgumentBuffersTier = MetalConstants.ArgumentBuffersTier2,
        // Metal 4 (MTLGPUFamilyMetal4) needs macOS 26 and an Apple7 or later GPU.
        Metal4 = osVersion.Major >= 26,
        CoherentDeviceMemory = osVersion.Major >= 15,
        // The probe kernel cannot run for a GPU that is not present; Metal 4 on a family with matrix units is what decides it on a live one.
        TensorOps = MetalTensorOps.Offered(family.Generation, osVersion.Major >= 26),
        KnownOsVersion = osVersion.ToString(),
    };

    /// <summary>Reads the properties of <paramref name="device"/>. The caller holds an autorelease pool.</summary>
    public static MetalDeviceProperties Query(nint device)
    {
        int apple = 0;
        foreach (var (family, generation) in new[] { (MetalConstants.FamilyApple10, 10), (MetalConstants.FamilyApple9, 9), (MetalConstants.FamilyApple8, 8), (MetalConstants.FamilyApple7, 7) })
        {
            if (Supports(device, family))
            {
                apple = generation;
                break;
            }
        }

        bool metal3 = Supports(device, MetalConstants.FamilyMetal3);
        ulong argumentBuffers = ObjCRuntime.SendUInt64(device, Selectors.ArgumentBuffersSupport);
        // The kernels take buffer GPU addresses (MTLBuffer.gpuAddress, macOS 13) inside their argument struct, which needs argument
        // buffers tier 2. The Metal 3 family implies both, but paravirtual GPUs (CI) report tier 2 without claiming the family.
        var missing = new List<string>();
        if (!OperatingSystem.IsMacOSVersionAtLeast(13))
        {
            missing.Add("macOS 13 or later (buffer GPU addresses)");
        }

        if (argumentBuffers < MetalConstants.ArgumentBuffersTier2)
        {
            missing.Add("argument buffers tier 2");
        }

        var threads = ObjCRuntime.SendSize(device, Selectors.MaxThreadsPerThreadgroup);
        ulong registryId = ObjCRuntime.SendUInt64(device, Selectors.RegistryId);
        bool metal4 = Supports(device, MetalConstants.FamilyMetal4);
        return new MetalDeviceProperties
        {
            Handle = device,
            Name = Foundation.ToManaged(ObjCRuntime.Send(device, Selectors.Name)),
            Architecture = QueryArchitecture(device),
            RegistryId = registryId,
            GpuCores = GpuCoresOf(registryId),
            UnifiedMemory = ObjCRuntime.SendBool(device, Selectors.HasUnifiedMemory) != 0,
            WorkingSetBytes = (long)ObjCRuntime.SendUInt64(device, Selectors.RecommendedMaxWorkingSetSize),
            MaxBufferBytes = (long)ObjCRuntime.SendUInt64(device, Selectors.MaxBufferLength),
            MaxSharedMemory = Math.Min(MaxKernelSharedMemory, (long)ObjCRuntime.SendUInt64(device, Selectors.MaxThreadgroupMemoryLength)),
            MaxThreadsPerThreadgroup = (long)threads.Width,
            AppleFamily = apple,
            Metal3 = metal3,
            Mac2 = Supports(device, MetalConstants.FamilyMac2),
            ArgumentBuffersTier = argumentBuffers,
            Metal4 = metal4,
            CoherentDeviceMemory = OperatingSystem.IsMacOSVersionAtLeast(15),
            TensorOps = missing.Count == 0 && MetalTensorOps.Offered(apple, metal4) && MetalTensorOps.Probe(device),
            MissingFeatures = missing,
        };
    }

    /// <summary>The <c>gpu-core-count</c> of the IORegistry entry <paramref name="registryId"/>, or 0 when it has none.</summary>
    private static int GpuCoresOf(ulong registryId)
        => IOKit.RegistryNumber(registryId, "gpu-core-count") is long cores && cores is > 0 and <= int.MaxValue ? (int)cores : 0;

    /// <summary><c>device.architecture.name</c>, or null before macOS 14 (or when it is empty).</summary>
    private static string? QueryArchitecture(nint device)
    {
        if (ObjCRuntime.SendBool(device, Selectors.RespondsToSelector, Selectors.Architecture) == 0)
        {
            return null;
        }

        nint architecture = ObjCRuntime.Send(device, Selectors.Architecture);
        string name = architecture == 0 ? "" : Foundation.ToManaged(ObjCRuntime.Send(architecture, Selectors.Name));
        return name.Length == 0 ? null : name;
    }

    /// <summary>
    /// The OS version with its build (<c>kern.osversion</c>, e.g. <c>15.3.1 (24D70)</c>): Metal's compiler ships with the OS, and a new
    /// build (also a Rapid Security Response, whose build gets a letter suffix) may change it without changing the version number.
    /// </summary>
    internal static string OsVersionWithBuild()
    {
        string version = Environment.OSVersion.Version.ToString();
        string? build = OperatingSystem.IsMacOS() ? LibSystem.SysctlString("kern.osversion") : null;
        return string.IsNullOrEmpty(build) ? version : $"{version} ({build})";
    }

    private static bool Supports(nint device, nint family) => ObjCRuntime.SendBool(device, Selectors.SupportsFamily, family) != 0;

    /// <summary>
    /// Device features with the neutral names of <see cref="DeviceFeatures"/>: half precision and SIMD-group operations exist on every
    /// GPU the provider lists, as is <see cref="DeviceFeatures.IntDot"/> (emulated); <c>simdgroup_matrix</c> is <see cref="DeviceFeatures.MatrixF16Small"/> (8x8 fragments, so the kernels
    /// written for the 16x16 fragments of <see cref="DeviceFeatures.MatrixF16"/> keep their SIMT fallbacks); Metal 4 tensor operations on
    /// matrix units (GPU family 10 on) are <see cref="DeviceFeatures.MatrixTensorOps"/>.
    /// </summary>
    public IReadOnlySet<string> Features()
    {
        // int_dot: Metal has no packed int8 dot instruction; the integer-dot matvecs compile to unpacked integer multiply-adds, which
        // still beat the f32 matvecs for Q8_0 decode (fewer bytes of activations per weight byte).
        var features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot };
        if (CoherentDeviceMemory)
        {
            features.Add(DeviceFeatures.CoherentDeviceMemory);
        }

        if (AppleFamily >= 7 || Mac2)
        {
            // simdgroup_matrix (8x8 f16 / f32 fragments): Apple7 (A14, M1) and later, and the Mac2 family.
            features.Add(DeviceFeatures.MatrixF16Small);
            if (TensorOps)
            {
                features.Add(DeviceFeatures.MatrixTensorOps);
            }
        }

        return features;
    }

    public DeviceInfo ToDeviceInfo(int index) => new()
    {
        Provider = MetalProvider.ProviderName,
        Index = index,
        Name = Name,
        Kind = UnifiedMemory ? DeviceKind.IntegratedGpu : DeviceKind.DiscreteGpu,
        TotalMemory = WorkingSetBytes,
        Vendor = "Apple",
        Driver = KnownOsVersion ?? OsVersionWithBuild(),
        Uuid = RegistryId.ToString("X16", CultureInfo.InvariantCulture),
        Features = Features(),
        // #1170 (benchmarks/1170.md): graph front ends are 4-7.5x faster than the host on M6 (FFT Dft of #1022).
        PrefersGraphFrontEnds = true,
        ConcurrentWorkgroups = UnifiedMemory ? SmallDeviceWorkgroups : 0,
        PreferredPrefillRows = PreferredPrefillRowsOf(UnifiedMemory ? DeviceKind.IntegratedGpu : DeviceKind.DiscreteGpu),
        PlacementReserveBytes = PlacementReserveBytesOf(UnifiedMemory ? DeviceKind.IntegratedGpu : DeviceKind.DiscreteGpu),
        Capabilities = new Dictionary<string, string>
        {
            ["apple_family"] = AppleFamily.ToString(CultureInfo.InvariantCulture),
            [GpuCoresCapability] = GpuCores.ToString(CultureInfo.InvariantCulture),
            ["metal3"] = Metal3.ToString(),
            ["metal4"] = Metal4.ToString(),
            ["tensor_ops"] = TensorOps.ToString(),
            ["mac2"] = Mac2.ToString(),
            ["argument_buffers_tier"] = (ArgumentBuffersTier + 1).ToString(CultureInfo.InvariantCulture),
            ["unified_memory"] = UnifiedMemory.ToString(),
            ["max_shared_memory"] = MaxSharedMemory.ToString(CultureInfo.InvariantCulture),
            ["max_threads_per_threadgroup"] = MaxThreadsPerThreadgroup.ToString(CultureInfo.InvariantCulture),
            ["max_buffer_bytes"] = MaxBufferBytes.ToString(CultureInfo.InvariantCulture),
            ["subgroup_size"] = MetalCodeGenerator.SimdWidth.ToString(CultureInfo.InvariantCulture),
            ["architecture"] = Architecture ?? "",
        },
    };
}
