namespace Sharplight.Studio.ViewModels.Inspector;

/// <summary>One of this machine's devices in the artifacts tab: how many of the package's sets it uses and where a load gets its code.</summary>
/// <param name="Device">The device's name.</param>
/// <param name="Provider">The device's execution provider.</param>
/// <param name="Summary">Sets used / stale and whether a load compiles kernels or device code.</param>
/// <param name="Outlook">Per device target, where its entries come from (one line each).</param>
/// <param name="HasStale">Whether any of the package's sets is stale on the device.</param>
internal sealed record ArtifactDeviceRow(string Device, string Provider, string Summary, string Outlook, bool HasStale);
