namespace Sharplight.Runtime;

/// <summary>
/// A backend (Vulkan, CUDA, CPU, Metal, ...). Providers are cheap to construct; they only touch the
/// driver when <see cref="CheckAvailability"/> / <see cref="GetDevices"/> are called.
/// </summary>
/// <remarks>
/// <para>
/// Every provider implements the two-stage precompilation contract, so hosts precompile a model for any provider the same way:
/// </para>
/// <list type="number">
/// <item><see cref="CompilePortableAsync"/> generates the model's device code in the provider's portable format
/// (<see cref="PortableCodeFormat"/>) for a <see cref="DeviceProfile"/>, without a device or driver
/// (<see cref="PortableCodeSet"/>, stored as the <see cref="ArtifactTiers.Code"/> tier).</item>
/// <item><see cref="CompileDeviceSpecificAsync"/> has the driver of an opened device compile that portable code into its final,
/// hardware-specific form (<see cref="DeviceCodeSet"/>, stored as the <see cref="ArtifactTiers.Binary"/> tier).</item>
/// </list>
/// <para>
/// Loading then uses the best stage stored for a device on its own: device code whose descriptor matches the device and driver,
/// else portable code for its profile, else the kernels are compiled from source. Providers whose kernels need no precompilation
/// (the CPU) return empty sets from both stages. Vulkan: SPIR-V, then pipeline binaries (VK_KHR_pipeline_binary) or a pipeline
/// cache; Metal: AIR / a metallib, then an MTLBinaryArchive.
/// </para>
/// </remarks>
public interface IExecutionProvider : IDisposable
{
    /// <summary>Provider name (for example "vulkan" or "cpu").</summary>
    public string Name { get; }
    /// <summary>Detects whether the provider can run on this machine (driver/library present, ...).</summary>
    public ProviderAvailability CheckAvailability();
    /// <summary>Lists the devices in the driver's order; empty when the provider is unavailable. Defaults come from <see cref="DevicePreference"/>, not the first entry.</summary>
    public IReadOnlyList<DeviceInfo> GetDevices();
    /// <summary>
    /// Opens a device for compiling and running segments; the caller disposes it.
    /// </summary>
    /// <param name="device">A device from <see cref="GetDevices"/>.</param>
    /// <param name="options">Device options, or <see langword="null"/> for the defaults.</param>
    /// <exception cref="NotSupportedException">The provider is unavailable.</exception>
    public IComputeDevice OpenDevice(DeviceInfo device, DeviceOptions? options = null);

    /// <summary>
    /// Live memory figures of a device that need not be opened (no context, no allocation): what the operating system or driver reports
    /// as free now, so fit decisions can count what is actually available rather than the installed memory. Cheap; safe from any thread.
    /// <see cref="DeviceMemoryInfo.UsedByUs"/> is 0 (nothing of an opened device is counted), so <see cref="DeviceMemoryInfo.Capacity"/>
    /// is the available memory. The default (and providers that cannot ask without opening the device) returns <see langword="null"/>.
    /// </summary>
    /// <param name="device">A device from <see cref="GetDevices"/>.</param>
    /// <returns>The figures, or <see langword="null"/> when unknown.</returns>
    public DeviceMemoryInfo? QueryMemory(DeviceInfo device) => null;

    /// <summary>
    /// Whether the provider has kernels for weights stored as <paramref name="type"/>, so that a model with such weights can load on it. A
    /// capability query that needs no device. The default answers <see langword="true"/> (the provider makes no claim); the CPU provider,
    /// which every GPU provider falls back to for ops it lacks, answers from its kernels, so a type it rejects cannot load anywhere.
    /// </summary>
    /// <param name="type">The stored element type of a weight.</param>
    public bool SupportsWeightType(Sharplight.Tensors.DataType type) => true;

    /// <summary>
    /// The portable code format the provider generates in <see cref="CompilePortableAsync"/> (the <see cref="DeviceProfile.CodeTarget"/>
    /// of its profiles, e.g. <c>spirv_1_6</c>), or <see langword="null"/> when it has no portable stage (the CPU).
    /// </summary>
    public string? PortableCodeFormat { get; }

    /// <summary>Whether <see cref="CompilePortableAsync"/> generates code for <paramref name="profile"/> (a device of this provider in its format).</summary>
    /// <param name="profile">The device profile.</param>
    public bool CanCompileFor(DeviceProfile profile);

    /// <summary>
    /// Stage one: generates the device code of a model for <see cref="PortableCompilationRequest.Target"/> in
    /// <see cref="PortableCodeFormat"/> by running the request's workload on a compile-only device of that profile. Needs no device or
    /// driver, so it also works for devices that are not present. Code already stored with the model
    /// (<see cref="PortableCompilationRequest.Stored"/>) is reused.
    /// </summary>
    /// <param name="request">The profile and the model's compilation.</param>
    /// <param name="cancellationToken">Cancels the compilation between kernels.</param>
    /// <returns>The code; empty when the provider has no portable stage or the request has no target.</returns>
    /// <exception cref="NotSupportedException">The provider cannot compile for the request's profile (<see cref="CanCompileFor"/>).</exception>
    public Task<PortableCodeSet> CompilePortableAsync(PortableCompilationRequest request, CancellationToken cancellationToken = default);

    /// <summary>
    /// Completes portable code a device recorded while a model compiled (<see cref="CompilationArtifacts.PortableCodeFor"/>) with what
    /// the provider's portable stage adds on top of the kernels compilation itself produces, so a host that stores a load's recording
    /// (e.g. saving a package after loading) stores the same portable code as <see cref="CompilePortableAsync"/> would, without compiling
    /// the model's graphs again. Metal: a metallib per kernel where Apple's Metal toolchain is installed. Entries already in
    /// <paramref name="portable"/> or in <paramref name="stored"/> are reused. The default returns <paramref name="portable"/> unchanged.
    /// </summary>
    /// <param name="device">The device that recorded the code (an opened device or a profile's compile-only device of this provider).</param>
    /// <param name="portable">The recorded portable code of <paramref name="device"/>.</param>
    /// <param name="stored">Artifact sets stored with the model, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels between kernels.</param>
    /// <returns><paramref name="portable"/> with the added entries (the same instance when nothing was added).</returns>
    public Task<PortableCodeSet> CompletePortableCodeAsync(IComputeDevice device, PortableCodeSet portable, ICompilationCacheStore? stored = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        return Task.FromResult(portable);
    }

    /// <summary>
    /// Stage two: has the driver of <paramref name="device"/> compile <paramref name="portable"/> into its hardware-specific form for
    /// exactly that device model and driver build. Needs only the portable code, not the model. Every device with the same device
    /// identity and driver can use the result.
    /// </summary>
    /// <param name="device">An opened device of this provider.</param>
    /// <param name="portable">Portable code generated for the device's own profile (<see cref="IComputeDevice.CreateProfile"/>).</param>
    /// <param name="cancellationToken">Cancels between kernels.</param>
    /// <returns>The device code; empty when the provider has no device-specific stage or <paramref name="portable"/> is empty.</returns>
    /// <exception cref="ArgumentException">The device belongs to another provider, or the portable code was generated for another profile.</exception>
    public Task<DeviceCodeSet> CompileDeviceSpecificAsync(IComputeDevice device, PortableCodeSet portable, CancellationToken cancellationToken = default);

    /// <summary>
    /// Stage two for models that are no package: compiles <paramref name="portable"/> for <paramref name="device"/> and keeps the result where
    /// later loads on this device find it, the device's <see cref="IComputeDevice.ArtifactStore"/>. Code that is there already, or
    /// in <paramref name="stored"/>, is not compiled again where the provider keeps it per kernel. The default runs
    /// <see cref="CompileDeviceSpecificAsync"/> and adds its set to the store.
    /// </summary>
    /// <param name="device">An opened device of this provider.</param>
    /// <param name="portable">Portable code generated for the device's own profile.</param>
    /// <param name="stored">Artifact sets stored with the model, or <see langword="null"/>.</param>
    /// <param name="progress">Receives <see cref="LoadStage.DeviceCompiling"/> reports, or <see langword="null"/>. From any thread.</param>
    /// <param name="cancellationToken">Cancels between kernels; what was compiled is not kept then.</param>
    /// <returns>What was compiled and reused.</returns>
    /// <exception cref="ArgumentException">The device belongs to another provider, or the portable code was generated for another profile.</exception>
    public async Task<DeviceCodeStorage> StoreDeviceCodeAsync(IComputeDevice device, PortableCodeSet portable, ICompilationCacheStore? stored = null,
        IProgress<LoadProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(portable);
        var counter = new LoadProgressCounter(portable.IsEmpty ? null : progress, LoadStage.DeviceCompiling, portable.Entries.Count, device.Info.Name);
        var code = await CompileDeviceSpecificAsync(device, portable, cancellationToken).ConfigureAwait(false);
        device.ArtifactStore?.Add(code);
        counter.Complete();
        return new DeviceCodeStorage(code.IsEmpty ? 0 : portable.Entries.Count, code.ReusedEntries, code.TotalBytes);
    }

    /// <summary>
    /// Releases host memory the provider keeps for the next compilation (compiler sessions) and is not using now. The next compilation
    /// creates it again. The default does nothing.
    /// </summary>
    public void TrimCompilers()
    {
    }
}
