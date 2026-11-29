using Sharplight.Runtime;

namespace Sharplight.Studio.Services.Precompile;

/// <summary>What a precompile run compiles for: the devices of this machine (both stages) and devices that are not present (portable stage only).</summary>
/// <param name="LocalDevices">Every execution provider and device on this machine, as the library's *Precompile*.</param>
/// <param name="Profiles">Profiles of devices that are not present (known models or profile files).</param>
internal sealed record PrecompileTargets(bool LocalDevices, IReadOnlyList<DeviceProfile> Profiles)
{
    /// <summary>Only the devices of this machine.</summary>
    public static PrecompileTargets ThisMachine { get; } = new(true, []);
}
