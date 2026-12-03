using Sharplight.Package;

namespace Sharplight.Hub;

/// <summary>Passes the messages of a package operation to a pull's log, synchronously and in order.</summary>
/// <param name="log">The pull's log.</param>
internal sealed class PackageLogProgress(Action<string> log) : IProgress<PackageProgress>
{
    /// <summary>A receiver for <paramref name="log"/>, or <see langword="null"/> without a log.</summary>
    public static IProgress<PackageProgress>? For(Action<string>? log) => log is null ? null : new PackageLogProgress(log);

    /// <inheritdoc/>
    public void Report(PackageProgress value) => log(value.Message);
}
