using Sharplight.Package;

namespace Sharplight.FeedTool;

/// <summary>Writes package tool progress messages to a log synchronously (in order with the builder's own lines).</summary>
/// <param name="log">The log.</param>
internal sealed class LogProgress(Action<string> log) : IProgress<PackageProgress>
{
    /// <inheritdoc/>
    public void Report(PackageProgress value)
    {
        ArgumentNullException.ThrowIfNull(value);
        log(value.Message);
    }
}
