using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Hip.Interop;
using Sharplight.Runtime;

namespace Sharplight.Hip;

/// <summary>What the HIP provider knows about one AMD GPU, from the HIP runtime (<see cref="Query"/>) or a known model (<see cref="FromKnown"/>).</summary>
internal sealed class HipDeviceProperties
{
    /// <summary>LDS bytes a workgroup may use on RDNA (the kernels are lowered for it).</summary>
    public const long RdnaSharedMemory = 64 * 1024;

    /// <summary>Resident threads per compute unit of RDNA 3 / 4 (32 waves of 32 lanes on each of its two SIMDs).</summary>
    public const int RdnaThreadsPerComputeUnit = 2048;

    /// <summary>The device name.</summary>
    public required string Name { get; init; }

    /// <summary>The gfx architecture without target features (<c>gfx1100</c>).</summary>
    public required string Architecture { get; init; }

    /// <summary>Compute units.</summary>
    public int ComputeUnits { get; init; }

    /// <summary>Wavefront size.</summary>
    public int WarpSize { get; init; } = 32;

    /// <summary>Resident threads per compute unit.</summary>
    public int MaxThreadsPerComputeUnit { get; init; } = RdnaThreadsPerComputeUnit;

    /// <summary>Threads per block.</summary>
    public int MaxThreadsPerBlock { get; init; } = 1024;

    /// <summary>LDS bytes per block.</summary>
    public long SharedMemoryPerBlock { get; init; } = RdnaSharedMemory;

    /// <summary>L2 cache bytes, or 0.</summary>
    public long L2CacheBytes { get; init; }

    /// <summary>Device memory bytes.</summary>
    public long TotalMemory { get; init; }

    /// <summary>True for an APU.</summary>
    public bool Integrated { get; init; }

    /// <summary>The PCI address (<c>0000:03:00.0</c>), or empty.</summary>
    public string PciBusId { get; init; } = "";

    /// <summary>The device UUID as 32 upper-case hex digits, or null.</summary>
    public string? Uuid { get; init; }

    /// <summary>The HIP runtime version (<c>7.1</c>), or empty for a known model.</summary>
    public string RuntimeText { get; init; } = "";

    /// <summary>Why the provider cannot use the device, or null.</summary>
    public string? Unsupported => WarpSize != 32
        ? $"{Architecture} runs 64-lane wavefronts; the provider compiles wave32 kernels (RDNA) only so far"
        : !IsRdna(Architecture) ? $"{Architecture} is not an RDNA architecture (gfx10 / gfx11 / gfx12)" : null;

    /// <summary>True for the RDNA architectures (<c>gfx10xx</c>, <c>gfx11xx</c>, <c>gfx12xx</c>), the wave32 GPUs.</summary>
    public static bool IsRdna(string architecture)
        => architecture.Length == 7 && architecture.StartsWith("gfx1", StringComparison.Ordinal) && architecture[4] is '0' or '1' or '2';

    /// <summary>
    /// Device features with the neutral names of <see cref="DeviceFeatures"/>: half and bfloat16 arithmetic, wave collectives, the packed
    /// int8 dot product and a fixed subgroup size of 32. No matrix cores yet (WMMA forms of the cooperative-matrix kernels follow).
    /// </summary>
    public static IReadOnlySet<string> Features() => new HashSet<string>
    {
        DeviceFeatures.Float16, DeviceFeatures.BFloat16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot, DeviceFeatures.SubgroupSizeControl,
    };

    /// <summary>Reads the properties of HIP device <paramref name="ordinal"/>.</summary>
    /// <exception cref="HipException">A runtime call failed.</exception>
    public static unsafe HipDeviceProperties Query(int ordinal, int runtimeVersion)
    {
        byte* name = stackalloc byte[256];
        HipApi.Check(HipApi.hipDeviceGetName(name, 256, ordinal), "hipDeviceGetName");
        nuint total;
        HipApi.Check(HipApi.hipDeviceTotalMem(&total, ordinal), "hipDeviceTotalMem");
        var properties = new byte[HipApi.DevicePropertiesBufferBytes];
        string architecture;
        fixed (byte* p = properties)
        {
            HipApi.Check(HipApi.hipGetDevicePropertiesR0600(p, ordinal), "hipGetDeviceProperties");
            architecture = Marshal.PtrToStringUTF8((nint)(p + HipApi.GcnArchNameOffset)) ?? "";
        }

        byte* bus = stackalloc byte[64];
        string pci = HipApi.hipDeviceGetPCIBusId(bus, 64, ordinal) == 0 ? Marshal.PtrToStringUTF8((nint)bus) ?? "" : "";
        byte* uuid = stackalloc byte[16];
        string? uuidText = HipApi.hipDeviceGetUuid(uuid, ordinal) == 0 ? Convert.ToHexString(new ReadOnlySpan<byte>(uuid, 16)) : null;
        return new HipDeviceProperties
        {
            Name = Marshal.PtrToStringUTF8((nint)name) ?? $"AMD GPU {ordinal}",
            Architecture = BaseArchitecture(architecture),
            ComputeUnits = Attribute(HipDeviceAttribute.MultiprocessorCount, ordinal),
            WarpSize = Attribute(HipDeviceAttribute.WarpSize, ordinal),
            MaxThreadsPerComputeUnit = Attribute(HipDeviceAttribute.MaxThreadsPerMultiProcessor, ordinal),
            MaxThreadsPerBlock = Attribute(HipDeviceAttribute.MaxThreadsPerBlock, ordinal),
            SharedMemoryPerBlock = Attribute(HipDeviceAttribute.MaxSharedMemoryPerBlock, ordinal),
            L2CacheBytes = Attribute(HipDeviceAttribute.L2CacheSize, ordinal),
            Integrated = Attribute(HipDeviceAttribute.Integrated, ordinal) != 0,
            TotalMemory = (long)total,
            PciBusId = pci,
            Uuid = uuidText is null || uuidText.All(c => c == '0') ? null : uuidText,
            RuntimeText = RuntimeVersionText(runtimeVersion),
        };
    }

    /// <summary>The properties of a known model.</summary>
    public static HipDeviceProperties FromKnown(HipKnownGpu gpu) => new()
    {
        Name = gpu.Name,
        Architecture = gpu.Architecture,
        ComputeUnits = gpu.ComputeUnits,
        TotalMemory = (long)gpu.MemoryGiB << 30,
        Integrated = gpu.Integrated,
    };

    /// <summary><c>gfx90a</c> of <c>gfx90a:sramecc+:xnack-</c>.</summary>
    public static string BaseArchitecture(string gcnArchName)
    {
        int colon = gcnArchName.IndexOf(':');
        return (colon < 0 ? gcnArchName : gcnArchName[..colon]).Trim();
    }

    /// <summary><c>7.1</c> of HIP's version number <c>70151234</c> (major * 10,000,000 + minor * 100,000 + patch).</summary>
    public static string RuntimeVersionText(int version)
        => string.Create(CultureInfo.InvariantCulture, $"{version / 10_000_000}.{version / 100_000 % 100}");

    private static unsafe int Attribute(HipDeviceAttribute attribute, int ordinal)
    {
        int value;
        return HipApi.hipDeviceGetAttribute(&value, attribute, ordinal) == 0 ? value : 0;
    }

    /// <summary>The device as the provider lists it.</summary>
    /// <param name="index">The HIP device ordinal, or -1 for a known model.</param>
    public DeviceInfo ToDeviceInfo(int index) => new()
    {
        Provider = HipProvider.ProviderName,
        Index = index,
        Name = Name,
        Kind = Integrated ? DeviceKind.IntegratedGpu : DeviceKind.DiscreteGpu,
        TotalMemory = TotalMemory,
        Vendor = "AMD",
        Driver = RuntimeText.Length > 0 ? "HIP " + RuntimeText : "",
        Uuid = Uuid,
        Features = Features(),
        SubmissionBudgetMs = Integrated ? 250 : 0,
        ConcurrentWorkgroups = DeviceInfo.ConcurrentWorkgroupsOf(ComputeUnits, MaxThreadsPerComputeUnit),
        Capabilities = new Dictionary<string, string>
        {
            ["gfx_arch"] = Architecture,
            ["compute_units"] = ComputeUnits.ToString(CultureInfo.InvariantCulture),
            ["threads_per_compute_unit"] = MaxThreadsPerComputeUnit.ToString(CultureInfo.InvariantCulture),
            ["subgroup_size"] = WarpSize.ToString(CultureInfo.InvariantCulture),
            ["max_shared_memory"] = SharedMemoryPerBlock.ToString(CultureInfo.InvariantCulture),
            ["max_threads_per_block"] = MaxThreadsPerBlock.ToString(CultureInfo.InvariantCulture),
            ["l2_cache_bytes"] = L2CacheBytes.ToString(CultureInfo.InvariantCulture),
            ["pci_bus_id"] = PciBusId,
            ["hip_runtime"] = RuntimeText,
        },
    };
}
