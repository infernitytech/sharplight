namespace Sharplight.ModelFeed.Sets;

/// <summary>Devices a <see cref="FeedModelSet"/> is meant to run on (<see cref="FeedModelSet.Device"/>); the names of <see cref="MemoryRequirement.Device"/>.</summary>
public static class FeedSetDevices
{
    /// <summary>One or more GPUs: the components' GPU memory figures are summed.</summary>
    public const string Gpu = "gpu";

    /// <summary>The CPU and system memory: the components' CPU memory figures are summed.</summary>
    public const string Cpu = "cpu";
}
