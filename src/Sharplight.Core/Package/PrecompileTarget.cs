using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// What <see cref="PackageTools.PrecompileAsync"/> compiles a package for: every device of a provider, one device, or a device profile
/// without its device. Create one with <see cref="AllDevices"/>, <see cref="Device"/> or <see cref="Profile"/>; a run takes any mix and
/// writes everything in one append.
/// </summary>
public sealed class PrecompileTarget
{
    private PrecompileTarget(IExecutionProvider provider, DeviceInfo? device, DeviceProfile? profile)
    {
        ArgumentNullException.ThrowIfNull(provider);
        Provider = provider;
        DeviceInfo = device;
        DeviceProfile = profile;
    }

    /// <summary>The execution provider that compiles.</summary>
    public IExecutionProvider Provider { get; }

    /// <summary>The one device of a <see cref="Device"/> target, else <see langword="null"/>.</summary>
    public DeviceInfo? DeviceInfo { get; }

    /// <summary>The profile of a <see cref="Profile"/> target, else <see langword="null"/>.</summary>
    public DeviceProfile? DeviceProfile { get; }

    /// <summary>
    /// Every device of <paramref name="provider"/>, both stages (portable code and device code). An unavailable provider or one without
    /// devices is reported in <see cref="PackagePrecompileResult.Skipped"/>.
    /// </summary>
    /// <param name="provider">The execution provider.</param>
    public static PrecompileTarget AllDevices(IExecutionProvider provider) => new(provider, null, null);

    /// <summary>One device of <paramref name="provider"/>, both stages.</summary>
    /// <param name="provider">The execution provider of the device.</param>
    /// <param name="device">The device (one of <see cref="IExecutionProvider.GetDevices"/>).</param>
    public static PrecompileTarget Device(IExecutionProvider provider, DeviceInfo device)
    {
        ArgumentNullException.ThrowIfNull(device);
        return new(provider, device, null);
    }

    /// <summary>
    /// A device that is not present: the portable stage for its profile, and device code too where the provider compiles it without the
    /// device (<see cref="IOfflineDeviceCodeCompiler"/>). A profile the provider does not compile for (<see cref="IExecutionProvider.CanCompileFor"/>)
    /// is reported in <see cref="PackagePrecompileResult.Skipped"/>.
    /// </summary>
    /// <param name="provider">The provider that generates code for the profile (e.g. from <see cref="ExecutionProviderCatalog.TryFindForProfile"/>).</param>
    /// <param name="profile">The device profile (exported from a device, read from a file, or <see cref="ExecutionProviderCatalog.TryCreateKnownProfile"/>);
    /// its <see cref="Runtime.DeviceProfile.Name"/> names the device in the result.</param>
    public static PrecompileTarget Profile(IExecutionProvider provider, DeviceProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        return new(provider, null, profile);
    }

    /// <summary>Runs the target in <paramref name="session"/>.</summary>
    internal Task CompileAsync(PrecompileSession session)
    {
        if (DeviceInfo is { } device)
        {
            return session.CompileDeviceAsync(Provider, device);
        }

        return DeviceProfile is { } profile ? session.CompileProfileTargetAsync(Provider, profile) : session.CompileProviderAsync(Provider);
    }

    /// <inheritdoc/>
    public override string ToString()
        => DeviceInfo is { } device ? $"{Provider.Name} {device.Name}" : DeviceProfile is { } profile ? $"{Provider.Name} {profile.Name}" : $"{Provider.Name} (all devices)";
}
