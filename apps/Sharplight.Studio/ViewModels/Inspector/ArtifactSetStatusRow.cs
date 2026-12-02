namespace Sharplight.Studio.ViewModels.Inspector;

/// <summary>What one of this machine's devices makes of a stored artifact set (the selected set's *On this machine* list).</summary>
/// <param name="Device">The device's name and provider.</param>
/// <param name="Status">Used, stale, for another device or not used.</param>
/// <param name="Detail">The descriptor keys that differ from the device, or empty.</param>
/// <param name="IsStale">Whether the set is stale on the device (highlighted).</param>
internal sealed record ArtifactSetStatusRow(string Device, string Status, string Detail, bool IsStale)
{
    /// <summary>Whether <see cref="Detail"/> has text.</summary>
    public bool HasDetail => Detail.Length > 0;
}
