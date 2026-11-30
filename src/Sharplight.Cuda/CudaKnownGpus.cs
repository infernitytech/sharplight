namespace Sharplight.Cuda;

/// <summary>
/// NVIDIA GPU models the CUDA provider can build profiles for without having them (<see cref="CudaProvider.CreateKnownProfile"/>).
/// The kernels a device's lowering asks for depend on the compute capability, the opt-in shared memory (a function of the compute
/// capability), the multiprocessor count and the driver version, so a profile built from this table equals the one a live device
/// of the model exports. Add a model by its <c>cuDeviceGetName</c> name and SM count (<c>sharplight-convert profile --device cuda:N</c>
/// prints both as <c>name</c> and <c>compute_units</c>).
/// </summary>
internal static class CudaKnownGpus
{
    /// <summary>The models, by architecture.</summary>
    public static IReadOnlyList<CudaKnownGpu> All { get; } =
    [
        // Turing (7.5)
        new("tesla-t4", "Tesla T4", 75, 40, 15, 4),
        new("rtx-2080-ti", "NVIDIA GeForce RTX 2080 Ti", 75, 68, 11, 5),
        // Ampere (8.0, 8.6)
        new("a100-40gb", "NVIDIA A100-SXM4-40GB", 80, 108, 40, 40),
        new("a100-80gb", "NVIDIA A100-SXM4-80GB", 80, 108, 80, 40),
        new("a10", "NVIDIA A10", 86, 72, 24, 6),
        new("rtx-a6000", "NVIDIA RTX A6000", 86, 84, 48, 6),
        new("rtx-3060", "NVIDIA GeForce RTX 3060", 86, 28, 12, 3),
        new("rtx-3080", "NVIDIA GeForce RTX 3080", 86, 68, 10, 5),
        new("rtx-3090", "NVIDIA GeForce RTX 3090", 86, 82, 24, 6),
        // Ada Lovelace (8.9)
        new("l4", "NVIDIA L4", 89, 58, 23, 48),
        new("l40s", "NVIDIA L40S", 89, 142, 48, 96),
        new("rtx-6000-ada", "NVIDIA RTX 6000 Ada Generation", 89, 142, 48, 96),
        new("rtx-4060", "NVIDIA GeForce RTX 4060", 89, 24, 8, 24),
        new("rtx-4070", "NVIDIA GeForce RTX 4070", 89, 46, 12, 36),
        new("rtx-4080", "NVIDIA GeForce RTX 4080", 89, 76, 16, 64),
        new("rtx-4090", "NVIDIA GeForce RTX 4090", 89, 128, 24, 72),
        // Hopper (9.0)
        new("h100-pcie", "NVIDIA H100 PCIe", 90, 114, 80, 50),
        new("h100-sxm", "NVIDIA H100 80GB HBM3", 90, 132, 80, 50),
        new("h200", "NVIDIA H200", 90, 132, 141, 50),
        // Blackwell data center (10.0)
        new("b200", "NVIDIA B200", 100, 148, 180, 126),
        // Blackwell workstation and desktop (12.0)
        new("rtx-5070", "NVIDIA GeForce RTX 5070", 120, 48, 12, 48),
        new("rtx-5070-ti", "NVIDIA GeForce RTX 5070 Ti", 120, 70, 16, 64),
        new("rtx-5080", "NVIDIA GeForce RTX 5080", 120, 84, 16, 64),
        new("rtx-5090", "NVIDIA GeForce RTX 5090", 120, 170, 32, 96),
        new("rtx-pro-4500-blackwell", "NVIDIA RTX PRO 4500 Blackwell", 120, 82, 32, 0),
        new("rtx-pro-6000-blackwell", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 120, 188, 96, 128),
        new("rtx-pro-6000-blackwell-max-q", "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", 120, 188, 96, 128),
    ];

    /// <summary>The model <paramref name="id"/> (case-insensitive), or <see langword="null"/>.</summary>
    public static CudaKnownGpu? Find(string id) => All.FirstOrDefault(g => string.Equals(g.Id, id, StringComparison.OrdinalIgnoreCase));

    /// <summary>
    /// Shared memory per block with the opt-in attribute (<c>CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN</c>) of a compute
    /// capability, from the CUDA programming guide's table of technical specifications.
    /// </summary>
    public static long SharedMemoryOptin(int computeCapability) => computeCapability switch
    {
        75 => 64 * 1024,
        80 or 87 => 163 * 1024,
        90 or 100 or 103 => 227 * 1024,
        _ => 99 * 1024,
    };

    /// <summary>Shared memory per multiprocessor of a compute capability (informational).</summary>
    public static long SharedMemoryPerMultiprocessor(int computeCapability) => computeCapability switch
    {
        75 => 64 * 1024,
        80 or 87 => 164 * 1024,
        90 or 100 or 103 => 228 * 1024,
        _ => 100 * 1024,
    };

    /// <summary>Threads a multiprocessor of compute capability <paramref name="computeCapability"/> keeps resident (CUDA programming guide table).</summary>
    public static int ThreadsPerMultiprocessor(int computeCapability) => computeCapability switch
    {
        75 => 1024,
        80 or 90 or 100 or 103 => 2048,
        _ => 1536,
    };
}
