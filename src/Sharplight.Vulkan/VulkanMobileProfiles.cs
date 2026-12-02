using System.Globalization;
using Sharplight.Runtime;

namespace Sharplight.Vulkan;

/// <summary>
/// One Android GPU capability class (#710): the code-generation inputs of a phone GPU family within Android's Vulkan profiles
/// (VP_ANDROID_baseline_2022, the Android 15 minimums) — no cooperative matrix, so every GEMM is shader math; the family's
/// default subgroup size; its shared memory and workgroup limits; f16 and 8-bit dot-product arithmetic only as optional features.
/// </summary>
/// <param name="Id">Catalog id (<c>vulkan:&lt;id&gt;</c>).</param>
/// <param name="Vendor">Vendor as <see cref="DeviceInfo.Vendor"/> names it.</param>
/// <param name="Family">GPU family, for the profile name.</param>
/// <param name="SubgroupSize">Subgroup size the driver reports by default.</param>
/// <param name="SubgroupRange">Subgroup sizes the family can run (<c>minSubgroupSize-maxSubgroupSize</c>), for diagnostics.</param>
/// <param name="MaxSharedMemory">maxComputeSharedMemorySize.</param>
/// <param name="MaxWorkgroupThreads">maxComputeWorkGroupInvocations.</param>
internal sealed record VulkanMobileClass(string Id, string Vendor, string Family, int SubgroupSize, string SubgroupRange, int MaxSharedMemory, int MaxWorkgroupThreads)
{
    /// <summary>The device name of the class's profile.</summary>
    public string Name => $"Android Vulkan: {Family} (subgroup {SubgroupSize})";
}

/// <summary>
/// The Android Vulkan capability profiles (#710): device profiles of phone GPU classes, so the Vulkan lowering can be compiled
/// and checked within mobile limits without a phone (<see cref="VulkanProvider.CreateKnownProfile"/>, <c>sharplight-convert precompile
/// --profile vulkan:android-mali</c>), the way <c>CudaKnownGpus</c> / <c>MetalKnownFamilies</c> describe absent GPUs.
/// </summary>
/// <remarks>
/// <para>
/// The figures are the class's typical driver reports, not one phone's: real devices can report more (a larger subgroup range,
/// f16, integer dot products), and their exported profile (<see cref="IComputeDevice.CreateProfile"/>) is then the exact one. The
/// base profile carries only <see cref="DeviceFeatures.SubgroupOps"/>; <see cref="DeviceFeatures.Float16"/>,
/// <see cref="DeviceFeatures.IntDot"/> and <see cref="DeviceFeatures.SubgroupSizeControl"/> are optional
/// (<see cref="KnownDeviceOptions.OptionalFeatures"/>), since the Android profiles do not require them. Cooperative-matrix
/// features never appear.
/// </para>
/// <para>
/// Storage-buffer range: every kernel reaches its buffers through device addresses (<c>VK_KHR_buffer_device_address</c>, core and
/// required in Vulkan 1.3), never through storage-buffer descriptors, so <c>maxStorageBufferRange</c> (128 MiB in the baseline)
/// bounds nothing. What does is the largest allocation: a buffer above <c>maxMemoryAllocationSize</c> needs sparse binding, which
/// phone drivers lack, so larger <c>MatMul</c> / <c>Gather</c> weights are split into row ranges (#747,
/// <see cref="VulkanProfileDevice.LargestWeightBuffer"/>). The profiles record both (<c>max_storage_buffer_range</c>, <c>max_memory_allocation</c>, <c>sparse_binding</c>).
/// </para>
/// <para>
/// Cross-workgroup hand-offs are off (<c>cross_workgroup_fences</c> false): they need device-scope coherence in the Vulkan memory
/// model, which the 2022 baseline does not require and which is unverified on phone drivers. Driver bugs go into
/// <see cref="VulkanDriverWorkarounds"/>, not here.
/// </para>
/// </remarks>
internal static class VulkanMobileProfiles
{
    /// <summary>maxStorageBufferRange of VP_ANDROID_baseline_2022 (2^27).</summary>
    public const long BaselineStorageBufferRange = 1L << 27;

    /// <summary>maxMemoryAllocationSize every Vulkan 1.1 device must allow (2^30).</summary>
    public const long BaselineMaxAllocation = 1L << 30;

    /// <summary>Submission budget of integrated GPUs (as <see cref="PhysicalDeviceInfo"/> gives them): phones drive the display too.</summary>
    private const double SubmissionBudgetMs = 250;

    /// <summary>Workgroup hint of integrated GPUs whose driver reports no compute units.</summary>
    private const int ConcurrentWorkgroups = 64;

    /// <summary>Features a class may add (<see cref="KnownDeviceOptions.OptionalFeatures"/>).</summary>
    public static IReadOnlyList<string> OptionalFeatures { get; } = [DeviceFeatures.Float16, DeviceFeatures.IntDot, DeviceFeatures.SubgroupSizeControl];

    /// <summary>
    /// The classes: subgroup sizes 16 (Mali) to 128 (Adreno's wave128 mode), 16 and 32 KiB of shared memory. The PowerVR row is the
    /// most conservative guess (16 KiB, the Vulkan minimum) until a device is checked.
    /// </summary>
    public static IReadOnlyList<VulkanMobileClass> All { get; } =
    [
        new("android-adreno", "Qualcomm", "Qualcomm Adreno 6xx-8xx", 64, "64-128", 32768, 1024),
        new("android-adreno-wave128", "Qualcomm", "Qualcomm Adreno 6xx-8xx, wave128", 128, "64-128", 32768, 1024),
        new("android-mali", "ARM", "ARM Mali Valhall / 5th gen", 16, "16-16", 32768, 512),
        new("android-xclipse", "Samsung", "Samsung Xclipse (RDNA)", 32, "32-64", 32768, 1024),
        new("android-powervr", "Imagination", "Imagination PowerVR", 32, "32-32", 16384, 512),
    ];

    /// <summary>The class <paramref name="id"/> (case-insensitive), or null.</summary>
    public static VulkanMobileClass? Find(string id) => All.FirstOrDefault(c => string.Equals(c.Id, id, StringComparison.OrdinalIgnoreCase));

    /// <summary>The profile of <paramref name="mobile"/> with the optional features <paramref name="optional"/>, minus <paramref name="disabled"/>.</summary>
    public static DeviceProfile CreateProfile(VulkanMobileClass mobile, IEnumerable<string> optional, IEnumerable<string> disabled)
    {
        var features = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { DeviceFeatures.SubgroupOps };
        features.UnionWith(optional);
        var effective = DeviceFeatures.Effective(features, disabled);
        var deviceOptions = new DeviceOptions();
        var properties = new Dictionary<string, string>
        {
            ["known_device"] = VulkanProvider.ProviderName + ":" + mobile.Id,
            ["api_version"] = "1.3.0",
            ["subgroup_size"] = mobile.SubgroupSize.ToString(CultureInfo.InvariantCulture),
            ["subgroup_size_range"] = mobile.SubgroupRange,
            ["fp16"] = effective.Contains(DeviceFeatures.Float16).ToString(),
            ["cooperative_matrix"] = "False",
            ["integer_dot_product"] = effective.Contains(DeviceFeatures.IntDot).ToString(),
            ["max_shared_memory"] = mobile.MaxSharedMemory.ToString(CultureInfo.InvariantCulture),
            ["max_workgroup_threads"] = mobile.MaxWorkgroupThreads.ToString(CultureInfo.InvariantCulture),
            ["compute_units"] = "0",
            ["cross_workgroup_fences"] = "False",
            ["max_memory_allocation"] = BaselineMaxAllocation.ToString(CultureInfo.InvariantCulture),
            ["max_storage_buffer_range"] = BaselineStorageBufferRange.ToString(CultureInfo.InvariantCulture),
            ["sparse_binding"] = "False",
        };

        // The fields SpirvCodeGenerator.CreateProfile fills for a live device.
        return new DeviceProfile
        {
            Provider = VulkanProvider.ProviderName,
            Name = mobile.Name,
            Vendor = mobile.Vendor,
            Kind = DeviceKind.IntegratedGpu,
            CodeTarget = SpirvCodeGenerator.CodeTarget,
            SubgroupSize = mobile.SubgroupSize,
            MaxSharedMemory = mobile.MaxSharedMemory,
            Features = [.. effective.Order(StringComparer.Ordinal)],
            SubmissionBudgetMs = deviceOptions.ResolveSubmissionBudgetMs(SubmissionBudgetMs),
            ConcurrentWorkgroups = deviceOptions.ResolveConcurrentWorkgroups(ConcurrentWorkgroups),
            Properties = properties,
        };
    }
}
