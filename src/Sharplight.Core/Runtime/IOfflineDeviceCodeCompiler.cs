namespace Sharplight.Runtime;

/// <summary>
/// Implemented by execution providers that can also produce device code (the <see cref="ArtifactTiers.Binary"/> tier) for a
/// <see cref="DeviceProfile"/> without the device or its driver, because their machine code depends only on the device's architecture
/// (CUDA: SASS for the profile's compute capability from NVRTC, kind <c>cubin-arch</c>). Such sets are matched on the architecture, not
/// on a device model or driver build, and a device prefers device code its own driver compiled (<see cref="IExecutionProvider.CompileDeviceSpecificAsync"/>)
/// over them, and them over its portable code. Providers whose device code is the driver's own (Vulkan pipeline binaries, Metal binary
/// archives) do not implement it.
/// </summary>
public interface IOfflineDeviceCodeCompiler
{
    /// <summary>Whether <see cref="CompileWithDeviceCodeAsync"/> produces device code for <paramref name="profile"/>.</summary>
    /// <param name="profile">The device profile.</param>
    public bool CanCompileDeviceCodeFor(DeviceProfile profile);

    /// <summary>
    /// Both stages for a profile in one pass over the request's workload: the portable code
    /// (<see cref="IExecutionProvider.CompilePortableAsync"/> gives the same set) and the architecture's device code for every kernel of it.
    /// Code already stored with the model (<see cref="PortableCompilationRequest.Stored"/>) is reused where both tiers are stored.
    /// </summary>
    /// <param name="request">The profile and the model's compilation.</param>
    /// <param name="cancellationToken">Cancels the compilation between kernels.</param>
    /// <returns>The portable and the device code; both empty when the request has no target.</returns>
    /// <exception cref="NotSupportedException">The provider cannot compile device code for the request's profile (<see cref="CanCompileDeviceCodeFor"/>).</exception>
    public Task<OfflineCodeSets> CompileWithDeviceCodeAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default);
}
