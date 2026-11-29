namespace Sharplight.Cuda;

/// <summary>
/// The published specification of an NVIDIA GPU model, enough to build the profile a live device of that model exports
/// (<see cref="CudaKnownGpus"/>): what the driver reports as name, compute capability, multiprocessor count and memory.
/// </summary>
/// <param name="Id">Short identifier (<c>rtx-4090</c>).</param>
/// <param name="Name">The name <c>cuDeviceGetName</c> reports.</param>
/// <param name="ComputeCapability">Major * 10 + minor (89 for 8.9).</param>
/// <param name="Multiprocessors">Streaming multiprocessors (SMs); the lowering sizes grids and split-K plans by them.</param>
/// <param name="MemoryGiB">Device memory in GiB (placement only).</param>
/// <param name="L2CacheMiB">L2 cache in MiB, 0 when not listed (informational).</param>
internal sealed record CudaKnownGpu(string Id, string Name, int ComputeCapability, int Multiprocessors, int MemoryGiB, int L2CacheMiB);
