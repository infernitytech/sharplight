using Sharplight.Runtime;

namespace Sharplight.Package;

/// <summary>
/// A device that is not present, to precompile the portable stage for (<see cref="PackagePrecompiler"/>): its profile (exported from a
/// device, read from a file, or built for a known model with <see cref="ExecutionProviderCatalog.TryCreateKnownProfile"/>) and the
/// provider that generates code for it (<see cref="IExecutionProvider.CanCompileFor"/>, e.g. from
/// <see cref="ExecutionProviderCatalog.TryFindForProfile"/>).
/// </summary>
/// <param name="Provider">The execution provider that generates the code.</param>
/// <param name="Profile">The device profile; its <see cref="DeviceProfile.Name"/> names the device in the report.</param>
public sealed record DeviceProfileTarget(IExecutionProvider Provider, DeviceProfile Profile);
