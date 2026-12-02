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
