namespace Sharplight.Vulkan;

/// <summary>Where a device's driver pipeline cache (VkPipelineCache) lives.</summary>
internal enum PipelineCacheMode
{
    /// <summary>Seeded from the model's package or the artifact store, and saved to the store.</summary>
    Store,

    /// <summary>
    /// Empty when the device opens, never saved. The default on MoltenVK: its blob holds MSL source and vkCreatePipelineCache compiles
    /// every library of the seed with Metal, one after the other, whether a kernel needs it or not (#581).
    /// </summary>
    Memory,

    /// <summary>Pipelines are created without a cache.</summary>
    Off,
}
