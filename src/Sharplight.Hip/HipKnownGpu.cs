namespace Sharplight.Hip;

/// <summary>An AMD GPU model of <see cref="HipKnownGpus"/>: what a device profile needs without the GPU.</summary>
/// <param name="Id">Lower-case model id (<c>rx-7900-xtx</c>).</param>
/// <param name="Name">The name the HIP runtime reports.</param>
/// <param name="Architecture">The gfx architecture (<c>gfx1100</c>).</param>
/// <param name="ComputeUnits">Compute units.</param>
/// <param name="MemoryGiB">Device memory in GiB.</param>
/// <param name="Integrated">True for an APU (memory shared with the host).</param>
internal sealed record HipKnownGpu(string Id, string Name, string Architecture, int ComputeUnits, int MemoryGiB, bool Integrated = false);
