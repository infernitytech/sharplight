namespace Sharplight.Runtime;

/// <summary>
/// A device model an execution provider can describe without having it (<see cref="IKnownDeviceCatalog"/>): its profile is built from
/// the provider's specification of the model, so code can be precompiled for it on a machine that does not have it.
/// </summary>
/// <param name="Provider">The execution provider (<see cref="IExecutionProvider.Name"/>).</param>
/// <param name="Id">Short, stable identifier (lower case, e.g. <c>rtx-4090</c>), unique within the provider.</param>
/// <param name="Name">The device name as the provider reports it for a live device (<see cref="DeviceInfo.Name"/>).</param>
/// <param name="Description">One line for listings: architecture, compute units, memory.</param>
/// <param name="OptionalFeatures">
/// Features (<see cref="DeviceFeatures"/> names) a live device of this model only has when an optional component is installed on the
/// target machine (CUDA: <see cref="DeviceFeatures.LibraryGemm"/> with cuBLASLt); left out of the profile unless
/// <see cref="KnownDeviceOptions.OptionalFeatures"/> names them.
/// </param>
public sealed record KnownDevice(string Provider, string Id, string Name, string Description, IReadOnlyList<string> OptionalFeatures)
{
    /// <summary><c>provider:id</c>, the form <c>sharplight-convert precompile --profile</c> takes.</summary>
    public string QualifiedId => Provider + ":" + Id;
}
