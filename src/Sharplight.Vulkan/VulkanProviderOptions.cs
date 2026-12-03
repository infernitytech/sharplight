namespace Sharplight.Vulkan;

/// <summary>Options of the Vulkan execution provider (<c>services.AddVulkanProvider(options => ...)</c>).</summary>
public sealed class VulkanProviderOptions
{
    /// <summary>
    /// Enables the Khronos validation layer. The Vulkan instance is process-wide and created on first use, so only the options of
    /// the provider that creates it take effect. Default: off; the process override <c>SHARPLIGHT_VK_VALIDATION=1</c> turns it on.
    /// </summary>
    public bool EnableValidation { get; set; }

    /// <summary>
    /// Lists integrated GPUs (memory shared with the host) and CPU implementations (e.g. llvmpipe) as well as discrete ones. Default:
    /// <see langword="true"/>.
    /// </summary>
    public bool IncludeIntegrated { get; set; } = true;

    /// <summary>
    /// The Vulkan enumeration indices of the devices to list, which pins a process to some GPUs of a multi-GPU machine (Vulkan sees every
    /// GPU, whatever <c>CUDA_VISIBLE_DEVICES</c> says), or <see langword="null"/> (default) for every device. Without it the variable
    /// <c>SHARPLIGHT_VK_DEVICES=i[,j...]</c> applies.
    /// </summary>
    public ISet<int>? VisibleDevices { get; set; }

    /// <summary>
    /// The Vulkan library to load on macOS and Android, e.g. the Vulkan SDK's <c>libvulkan.1.dylib</c>, or <see langword="null"/>
    /// (default) for the bundled MoltenVK on macOS (the <c>Sharplight.Vulkan.MoltenVK</c> package) and the system loader on Android. Other
    /// platforms always use the system loader. The library is loaded once per process, when the first provider creates the Vulkan
    /// instance: set it before, a different path afterwards throws <see cref="InvalidOperationException"/>. Without it the variable
    /// <c>SHARPLIGHT_VULKAN_LIBRARY</c> applies.
    /// </summary>
    public string? LibraryPath { get; set; }
}
