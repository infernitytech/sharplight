using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;

namespace Sharplight.Cuda;

/// <summary>What one CUDA device reports through the driver API: identity, memory, limits and compute capability.</summary>
internal sealed class CudaDeviceProperties
{
    /// <summary>
    /// Shared memory the kernels are specialized for at most. The Slang kernels declare their shared arrays statically, and CUDA limits
    /// static shared memory to 48 KB per block (more needs dynamic shared memory and an opt-in per kernel, phase 2 of docs/cuda.md).
    /// </summary>

    /// <summary>Oldest compute capability the provider lists (Turing, the oldest the CUDA 13 compiler targets).</summary>
    public const int MinimumComputeCapability = 75;

    private CudaDeviceProperties()
    {
    }

    /// <summary>The driver's device ordinal (<c>CUdevice</c>).</summary>
    public int Ordinal { get; private init; }

    public string Name { get; private init; } = "";

    public Guid Uuid { get; private init; }

    public long TotalMemory { get; private init; }

    /// <summary>Compute capability as major * 10 + minor (e.g. 120 for 12.0).</summary>
    public int ComputeCapability { get; private init; }

    public int Multiprocessors { get; private init; }
    /// <summary>Threads one multiprocessor keeps resident at most (<c>MAX_THREADS_PER_MULTIPROCESSOR</c>).</summary>
    public int MaxThreadsPerMultiprocessor { get; private init; }

    public int WarpSize { get; private init; }

    public long MaxSharedMemoryPerBlock { get; private init; }

    public long MaxSharedMemoryOptin { get; private init; }

    public long MaxSharedMemoryPerMultiprocessor { get; private init; }

    /// <summary>Shared memory the driver reserves for every block that uses shared memory (bytes; 1 KB on compute capability 8.x-12.x).</summary>
    public long ReservedSharedMemoryPerBlock { get; private init; }

    public int MaxThreadsPerBlock { get; private init; }

    public long L2CacheBytes { get; private init; }

    public bool Integrated { get; private init; }

    public bool ClusterLaunch { get; private init; }

    public string PciBusId { get; private init; } = "";

    /// <summary>The CUDA version the driver implements (e.g. 13020 for 13.2).</summary>
    public int DriverVersion { get; private init; }

    /// <summary>Whether cuBLASLt (<c>Sharplight.Cuda.Blas</c>) is installed for the device: the library GEMM (<see cref="DeviceFeatures.LibraryGemm"/>).</summary>
    public bool CuBlasLt { get; private init; }

    /// <summary>The <see cref="CudaKnownGpus"/> model the properties were built from, or <see langword="null"/> for a queried device.</summary>
    public string? KnownGpu { get; private init; }

    /// <summary>
    /// Shared memory per block the kernels are specialized for: the device's opt-in maximum (kernels above the 48 KB static limit
    /// run with dynamic shared memory, see <see cref="SharedMemoryRewriter"/>), or <c>SHARPLIGHT_CUDA_MAX_SHARED</c> bytes
    /// (49152 keeps the static limit, the shared memory of the Vulkan provider).
    /// </summary>
    public long KernelSharedMemory => Math.Max(MaxSharedMemoryPerBlock, Math.Min(DiagnosticSwitches.MaxSharedMemory ?? MaxSharedMemoryOptin, MaxSharedMemoryOptin));

    /// <summary>Why the device is not listed, or null when it is usable.</summary>
    public string? Unsupported => ComputeCapability < MinimumComputeCapability
        ? $"compute capability {ComputeCapability / 10}.{ComputeCapability % 10} is below {MinimumComputeCapability / 10}.{MinimumComputeCapability % 10}"
        : WarpSize != 32 ? $"warp size {WarpSize}" : null;

    /// <summary>The driver version as text (<c>13.2</c>).</summary>
    public string DriverText => $"{DriverVersion / 1000}.{DriverVersion % 1000 / 10}";

    /// <summary>Reads the properties of device <paramref name="ordinal"/>.</summary>
    public static unsafe CudaDeviceProperties Query(int ordinal, int driverVersion)
    {
        int handle;
        CudaApi.Check(CudaApi.cuDeviceGet(&handle, ordinal), "cuDeviceGet");
        int device = handle;
        var name = stackalloc byte[256];
        CudaApi.Check(CudaApi.cuDeviceGetName(name, 256, device), "cuDeviceGetName");
        nuint total;
        CudaApi.Check(CudaApi.cuDeviceTotalMem(&total, device), "cuDeviceTotalMem");
        var uuid = stackalloc byte[16];
        CudaApi.Check(CudaApi.cuDeviceGetUuid(uuid, device), "cuDeviceGetUuid");

        int Attribute(CuDeviceAttribute attribute)
        {
            int value;
            CudaApi.Check(CudaApi.cuDeviceGetAttribute(&value, attribute, device), $"cuDeviceGetAttribute({attribute})");
            return value;
        }

        return new CudaDeviceProperties
        {
            Ordinal = device,
            Name = Marshal.PtrToStringUTF8((nint)name) ?? "",
            // The UUID bytes in the order nvidia-smi and Vulkan's deviceUUID print them.
            Uuid = new Guid(new ReadOnlySpan<byte>(uuid, 16), bigEndian: true),
            TotalMemory = (long)total,
            ComputeCapability = Attribute(CuDeviceAttribute.ComputeCapabilityMajor) * 10 + Attribute(CuDeviceAttribute.ComputeCapabilityMinor),
            Multiprocessors = Attribute(CuDeviceAttribute.MultiprocessorCount),
            MaxThreadsPerMultiprocessor = Attribute(CuDeviceAttribute.MaxThreadsPerMultiprocessor),
            WarpSize = Attribute(CuDeviceAttribute.WarpSize),
            MaxSharedMemoryPerBlock = Attribute(CuDeviceAttribute.MaxSharedMemoryPerBlock),
            MaxSharedMemoryOptin = Attribute(CuDeviceAttribute.MaxSharedMemoryPerBlockOptin),
            MaxSharedMemoryPerMultiprocessor = Attribute(CuDeviceAttribute.MaxSharedMemoryPerMultiprocessor),
            ReservedSharedMemoryPerBlock = Attribute(CuDeviceAttribute.ReservedSharedMemoryPerBlock),
            MaxThreadsPerBlock = Attribute(CuDeviceAttribute.MaxThreadsPerBlock),
            L2CacheBytes = Attribute(CuDeviceAttribute.L2CacheSize),
            Integrated = Attribute(CuDeviceAttribute.Integrated) != 0,
            ClusterLaunch = Attribute(CuDeviceAttribute.ClusterLaunch) != 0,
            PciBusId = string.Create(CultureInfo.InvariantCulture,
                $"{Attribute(CuDeviceAttribute.PciDomainId):x4}:{Attribute(CuDeviceAttribute.PciBusId):x2}:{Attribute(CuDeviceAttribute.PciDeviceId):x2}"),
            DriverVersion = driverVersion,
            CuBlasLt = CudaBlas.Available,
        };
    }

    /// <summary>
    /// The properties a device of model <paramref name="gpu"/> reports with a driver of CUDA version <paramref name="driverVersion"/>, for
    /// the profile of a device that is not present (<see cref="CudaProvider.CreateKnownProfile"/>). Limits that the driver reports the same
    /// way for every GPU of a compute capability (warp size, shared memory, threads per block) come from the compute capability.
    /// </summary>
    public static CudaDeviceProperties FromKnown(CudaKnownGpu gpu, int driverVersion, bool cuBlasLt) => new()
    {
        Ordinal = -1,
        Name = gpu.Name,
        TotalMemory = (long)gpu.MemoryGiB << 30,
        ComputeCapability = gpu.ComputeCapability,
        Multiprocessors = gpu.Multiprocessors,
        MaxThreadsPerMultiprocessor = CudaKnownGpus.ThreadsPerMultiprocessor(gpu.ComputeCapability),
        WarpSize = 32,
        MaxSharedMemoryPerBlock = 48 * 1024,
        MaxSharedMemoryOptin = CudaKnownGpus.SharedMemoryOptin(gpu.ComputeCapability),
        MaxSharedMemoryPerMultiprocessor = CudaKnownGpus.SharedMemoryPerMultiprocessor(gpu.ComputeCapability),
        ReservedSharedMemoryPerBlock = gpu.ComputeCapability >= 80 ? 1024 : 0,
        MaxThreadsPerBlock = 1024,
        L2CacheBytes = (long)gpu.L2CacheMiB << 20,
        ClusterLaunch = gpu.ComputeCapability >= 90,
        DriverVersion = driverVersion,
        CuBlasLt = cuBlasLt,
        KnownGpu = gpu.Id,
    };

    /// <summary>Device features with the neutral names of <see cref="DeviceFeatures"/>, see <see cref="FeaturesFor"/>.</summary>
    /// <remarks>
    /// Adds <see cref="DeviceFeatures.LibraryGemm"/> from compute capability 8.0 when cuBLASLt (package <c>Sharplight.Cuda.Blas</c>) is
    /// installed (<see cref="CuBlasLt"/>).
    /// </remarks>
    public IReadOnlySet<string> Features()
    {
        var features = new HashSet<string>(FeaturesFor(ComputeCapability));
        if (ComputeCapability >= 80 && CuBlasLt)
        {
            features.Add(DeviceFeatures.LibraryGemm);
        }

        // GeForce cards run f16 MMAs with f32 accumulation at half the rate of f16 accumulation (the professional and data-center parts of
        // the same compute capability at full rate), which only the model name tells.
        if (ComputeCapability >= 80 && Name.Contains("GeForce", StringComparison.OrdinalIgnoreCase))
        {
            features.Add(DeviceFeatures.HalfRateF32Accumulation);
        }

        // The block-scaled E4M3 MMA (gemm_fp8_tma.cu, F8N_BLOCK_SCALED) is in the family-specific PTX of 12.x (compute_120f), which drivers JIT from CUDA 12.9.
        if (ComputeCapability / 10 == 12 && DriverVersion >= 12090)
        {
            features.Add(DeviceFeatures.BlockScaledFp8);
            // The block-scaled E2M1 MMA (gemm_fp4_native.cu) is in the same family-specific PTX.
            features.Add(DeviceFeatures.BlockScaledFp4);
            // setmaxnreg (gemm_fp8_tma.cu, F8N_WG) is in the same family-specific PTX. The driver's compilation of that PTX drops it
            // (benchmarks.md section 92), so the copy warpgroup only pays with NVRTC's machine code (NvrtcTranslator.CompilesSass).
            if (DiagnosticSwitches.NvrtcSass != "0")
            {
                features.Add(DeviceFeatures.RegisterReallocation);
            }
        }

        return features;
    }

    /// <summary>
    /// Device features of a compute capability. Every listed GPU (7.5 and later) has half-precision arithmetic, warp collectives, the
    /// packed int8 dot product (<c>dp4a</c>) and a fixed warp size of 32 (<see cref="DeviceFeatures.SubgroupSizeControl"/>). From 8.0
    /// (Ampere) the tensor cores run the cooperative-matrix kernels through their CUDA forms (<c>cuda_mma.slang</c>: <c>ldmatrix</c> and
    /// <c>mma.sync</c> on f16, bf16 and int8 with the MMA register layout, <see cref="DeviceFeatures.MatrixMmaLayout"/>), and bfloat16
    /// is native, K-quant decode GEMMs run on the hand-written kernel (<see cref="DeviceFeatures.NativeGemmKQuant"/>), and causal prefill attention runs on
    /// the hand-written flash-attention kernel (<see cref="DeviceFeatures.NativeAttention"/>);
    /// from 8.9 (Ada, Hopper, Blackwell) also E4M3 (<c>mma.sync ... e4m3</c>), the 8-bit float types and the hand-written
    /// FP8 GEMM (<see cref="DeviceFeatures.NativeGemmFp8"/>); from 9.0 (Hopper, Blackwell) tensor copies
    /// (<see cref="DeviceFeatures.TensorCopies"/>); on 12.x (Blackwell workstation and desktop GPUs) with a CUDA 12.9 driver or later
    /// (<see cref="Features"/>) the block-scaled E4M3 and E2M1 MMAs (<see cref="DeviceFeatures.BlockScaledFp8"/>, <see cref="DeviceFeatures.BlockScaledFp4"/>). Turing (7.5) has
    /// <c>mma.sync</c> only in smaller shapes and keeps the SIMT kernels.
    /// </summary>
    public static IReadOnlySet<string> FeaturesFor(int computeCapability)
    {
        var features = new HashSet<string> { DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot, DeviceFeatures.SubgroupSizeControl };
        if (computeCapability >= 80)
        {
            features.UnionWith([DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16, DeviceFeatures.MatrixInt8, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.BFloat16,
                DeviceFeatures.NativeGemmF16, DeviceFeatures.NativeGemmMoe, DeviceFeatures.NativeGemmKQuant, DeviceFeatures.NativeAttention]);
        }

        if (computeCapability >= 89)
        {
            // The hand-written FP8 GEMM (gemm_fp8_native.cu): 99 KB of dynamic shared memory, which every GPU from 8.9 has.
            features.UnionWith([DeviceFeatures.MatrixFp8, DeviceFeatures.Float8, DeviceFeatures.NativeGemmFp8]);
        }

        if (computeCapability == 89)
        {
            // Ada: f16 MMAs with f32 accumulation at half rate on GeForce cards, int8 at four times that, so K-quant prompt GEMMs run on
            // the int8 MMA GEMM (gemm_mmq_native.cu; RTX 4090, benchmarks.md section 147).
            features.UnionWith([DeviceFeatures.NativeGemmInt8, DeviceFeatures.NativeGemmInt8Preferred]);
        }
        else if (computeCapability is >= 120 and < 130)
        {
            // Blackwell workstation / desktop: f16 MMAs with f32 accumulation at full rate, int8 at twice that. Q4_K / Q5_K prompt GEMMs
            // from 65 rows (raw ring, benchmarks.md section 198) and large Q8_0 ones from 128 still win on the int8 MMA GEMM, Q6_K only
            // from 1024 (no NativeGemmInt8Preferred; RTX PRO 6000 section 155, RTX PRO 4500 sections 198 / 199). The kernel's two stages of
            // 128-token tiles need 96 KB of dynamic shared memory; 12.0 allows 99 KB per block.
            features.Add(DeviceFeatures.NativeGemmInt8);
        }

        if (computeCapability >= 90)
        {
            // Tensor copies (cp.async.bulk.tensor with mbarriers): the warp-specialized FP8 GEMM (gemm_fp8_tma.cu).
            features.Add(DeviceFeatures.TensorCopies);
        }

        return features;
    }

    public DeviceInfo ToDeviceInfo(int index) => new()
    {
        Provider = CudaProvider.ProviderName,
        Index = index,
        Name = Name,
        Kind = Integrated ? DeviceKind.IntegratedGpu : DeviceKind.DiscreteGpu,
        TotalMemory = TotalMemory,
        Vendor = "NVIDIA",
        Driver = DriverText,
        // The canonical DeviceInfo.Uuid format (#1754): the 16 bytes as 32 uppercase hex digits, as Vulkan's deviceUUID.
        Uuid = Uuid.ToString("N").ToUpperInvariant(),
        Features = Features(),
        SubmissionBudgetMs = Integrated ? 250 : 0,
        // #817 (benchmarks §301.4): graph front ends are 1.3-9x faster than the host within the parity bounds.
        PrefersGraphFrontEnds = true,
        ConcurrentWorkgroups = DeviceInfo.ConcurrentWorkgroupsOf(Multiprocessors, MaxThreadsPerMultiprocessor),
        Capabilities = new Dictionary<string, string>
        {
            ["compute_capability"] = $"{ComputeCapability / 10}.{ComputeCapability % 10}",
            ["compute_units"] = Multiprocessors.ToString(CultureInfo.InvariantCulture),
            ["threads_per_compute_unit"] = MaxThreadsPerMultiprocessor.ToString(CultureInfo.InvariantCulture),
            ["subgroup_size"] = WarpSize.ToString(CultureInfo.InvariantCulture),
            ["max_shared_memory"] = KernelSharedMemory.ToString(CultureInfo.InvariantCulture),
            ["max_shared_memory_optin"] = MaxSharedMemoryOptin.ToString(CultureInfo.InvariantCulture),
            ["max_shared_memory_per_sm"] = MaxSharedMemoryPerMultiprocessor.ToString(CultureInfo.InvariantCulture),
            ["max_threads_per_block"] = MaxThreadsPerBlock.ToString(CultureInfo.InvariantCulture),
            ["l2_cache_bytes"] = L2CacheBytes.ToString(CultureInfo.InvariantCulture),
            ["cluster_launch"] = ClusterLaunch.ToString(),
            ["pci_bus_id"] = PciBusId,
            ["cuda_driver"] = DriverText,
            ["cublaslt"] = KnownGpu is not null ? (CuBlasLt ? "assumed" : "none")
                : CudaBlas.Version == 0 ? "none" : $"{CudaBlas.Version / 10000}.{CudaBlas.Version / 100 % 100}.{CudaBlas.Version % 100}",
        },
    };

    /// <summary>Parses a CUDA version as <c>major.minor</c> (<c>13.0</c>) into the driver API's form (13000).</summary>
    public static bool TryParseDriverVersion(string text, out int version)
    {
        version = 0;
        var parts = text.Trim().Split('.');
        if (parts.Length is < 1 or > 2 || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int major))
        {
            return false;
        }

        int minor = 0;
        if (parts.Length == 2 && (!int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out minor) || minor > 99))
        {
            return false;
        }

        version = major * 1000 + minor * 10;
        return true;
    }
}
