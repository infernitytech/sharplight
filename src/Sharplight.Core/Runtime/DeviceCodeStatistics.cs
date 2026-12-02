namespace Sharplight.Runtime;

/// <summary>
/// What a device's compilations did with kernels and stored code (<see cref="IComputeDevice.CodeStatistics"/>): totals since the device
/// was opened, or the difference of two snapshots (<see cref="op_Subtraction"/>) for one load (<see cref="ModelLoadStatistics"/>).
/// Provider-neutral: each provider maps its own stages onto these counts (Vulkan: SPIR-V, pipelines, kernel binaries or the pipeline
/// cache; CUDA: PTX, modules, cubins; Metal: MSL, pipelines, the binary archive).
/// </summary>
/// <param name="Kernels">Kernels the compilations needed (each compiled segment counts its distinct kernels).</param>
/// <param name="KernelsFromCache">Of <paramref name="Kernels"/>, those whose portable code came from a cache (the model's artifact sets,
/// the artifact store or the process's own recording) instead of the kernel compiler.</param>
/// <param name="Pipelines">Pipelines (CUDA: kernel modules) created from kernels.</param>
/// <param name="PipelinesFromDeviceCode">Of <paramref name="Pipelines"/>, those created from stored device code (kernel binaries, cubins,
/// a binary archive) without the driver compiling them.</param>
/// <param name="RejectedDeviceCode">Stored device code that was present but not used: damaged, or for another GPU, driver, OS build
/// or kernel ABI (the kernel was then compiled from its portable code).</param>
/// <param name="PipelineTime">Time spent creating pipelines (summed over threads, so it can exceed the wall time).</param>
public readonly record struct DeviceCodeStatistics(long Kernels, long KernelsFromCache, long Pipelines, long PipelinesFromDeviceCode,
    long RejectedDeviceCode, TimeSpan PipelineTime)
{
    /// <summary>Kernels compiled by the kernel compiler (Slang, and NVRTC on CUDA): <see cref="Kernels"/> minus <see cref="KernelsFromCache"/>.</summary>
    public long KernelsCompiled => Kernels - KernelsFromCache;

    /// <summary>Pipelines the driver compiled from portable code: <see cref="Pipelines"/> minus <see cref="PipelinesFromDeviceCode"/>.</summary>
    public long PipelinesCompiled => Pipelines - PipelinesFromDeviceCode;

    /// <summary>The sum of two statistics.</summary>
    /// <param name="a">The first statistics.</param>
    /// <param name="b">The second statistics.</param>
    public static DeviceCodeStatistics operator +(DeviceCodeStatistics a, DeviceCodeStatistics b)
        => new(a.Kernels + b.Kernels, a.KernelsFromCache + b.KernelsFromCache, a.Pipelines + b.Pipelines,
            a.PipelinesFromDeviceCode + b.PipelinesFromDeviceCode, a.RejectedDeviceCode + b.RejectedDeviceCode, a.PipelineTime + b.PipelineTime);

    /// <summary>What happened between two snapshots of the same device.</summary>
    /// <param name="after">The later snapshot.</param>
    /// <param name="before">The earlier snapshot.</param>
    public static DeviceCodeStatistics operator -(DeviceCodeStatistics after, DeviceCodeStatistics before)
        => new(after.Kernels - before.Kernels, after.KernelsFromCache - before.KernelsFromCache, after.Pipelines - before.Pipelines,
            after.PipelinesFromDeviceCode - before.PipelinesFromDeviceCode, after.RejectedDeviceCode - before.RejectedDeviceCode,
            after.PipelineTime - before.PipelineTime);

    /// <inheritdoc/>
    public override string ToString()
        => $"{Kernels} kernels ({KernelsFromCache} from caches, {KernelsCompiled} compiled), {Pipelines} pipelines ({PipelinesFromDeviceCode} from stored device code, "
            + $"{PipelinesCompiled} compiled by the driver, {PipelineTime.TotalMilliseconds:F0} ms summed), {RejectedDeviceCode} stored device code rejected";
}
