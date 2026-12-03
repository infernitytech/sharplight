using Sharplight.Package;
using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Precompile;

/// <summary>
/// Precompiles library packages for every execution provider and device available on this machine (portable code, then device code;
/// identical devices share) and, on request, for devices that are not present (the portable stage for their profiles), and writes the
/// result into the package in place.
/// </summary>
internal interface IPrecompileService
{
    /// <summary>Whether <paramref name="path"/> is being precompiled right now (it must not be loaded meanwhile).</summary>
    public bool IsBusy(string path);

    /// <summary>
    /// Precompiles the package at <paramref name="path"/> and stores the code in it (crash-safe append). The caller makes sure the model
    /// is not resident.
    /// </summary>
    /// <param name="path">The <c>.slm</c> package.</param>
    /// <param name="progress">Receives the stage of each provider and device (on the compiling thread).</param>
    /// <param name="cancellationToken">Cancels before anything is written.</param>
    /// <returns>What was produced, stored and skipped.</returns>
    /// <exception cref="InvalidOperationException">The package is already being precompiled.</exception>
    public Task<PackagePrecompileResult> PrecompileAsync(string path, IProgress<PrecompileProgress> progress, CancellationToken cancellationToken);

    /// <summary>
    /// Precompiles the package at <paramref name="path"/> for <paramref name="targets"/> in one run and stores the code in it (crash-safe
    /// append). A profile no provider compiles for is reported as skipped.
    /// </summary>
    /// <param name="path">The <c>.slm</c> package.</param>
    /// <param name="targets">This machine's devices and the profiles of devices that are not present.</param>
    /// <param name="progress">Receives the stage of each provider, device and profile (on the compiling thread).</param>
    /// <param name="cancellationToken">Cancels before anything is written.</param>
    /// <returns>What was produced, stored and skipped.</returns>
    /// <exception cref="InvalidOperationException">The package is already being precompiled.</exception>
    public Task<PackagePrecompileResult> PrecompileAsync(string path, PrecompileTargets targets, IProgress<PrecompileProgress> progress,
        CancellationToken cancellationToken);

    /// <summary>The device models the registered providers can build profiles for without having them (CUDA GPUs), in listing order.</summary>
    public IReadOnlyList<KnownDevice> KnownDevices();

    /// <summary>The profile of <paramref name="device"/> on the target machine <paramref name="options"/>.</summary>
    /// <exception cref="ArgumentException">Unparsable driver version or an optional feature the model does not have.</exception>
    public DeviceProfile CreateKnownProfile(KnownDevice device, KnownDeviceOptions options);

    /// <summary>Whether a registered execution provider generates code for <paramref name="profile"/> (a profile file from another machine).</summary>
    public bool CanCompileFor(DeviceProfile profile);

    /// <summary>
    /// Checks the package's stored artifact sets against every device of this machine that keeps precompiled artifacts (the GPU providers):
    /// per device which sets it uses, which are stale (another driver or OS build, kernel ABI or compiler) and why, and what a load would
    /// compile. Opens the devices briefly; compiles and reads no entry.
    /// </summary>
    /// <param name="path">The <c>.slm</c> package.</param>
    /// <param name="cancellationToken">Cancels between devices.</param>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    public Task<PackageArtifactCheck> CheckArtifactsAsync(string path, CancellationToken cancellationToken);

    /// <summary>
    /// Removes artifact sets from the package by id (<see cref="PackageArtifactCheck.StaleSets"/>), then optionally compacts the file. The
    /// caller makes sure the model is not resident.
    /// </summary>
    /// <param name="path">The <c>.slm</c> package.</param>
    /// <param name="setIds">Ids (section names) of the sets to remove.</param>
    /// <param name="compact">Whether to rewrite the file without the removed bytes afterwards.</param>
    /// <param name="cancellationToken">Cancels before anything is written.</param>
    /// <exception cref="InvalidOperationException">The package is being precompiled.</exception>
    public Task<ArtifactPruneResult> PruneArtifactSetsAsync(string path, IReadOnlySet<string> setIds, bool compact, CancellationToken cancellationToken);
}
