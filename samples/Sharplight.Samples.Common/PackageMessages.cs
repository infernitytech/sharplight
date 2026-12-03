using Sharplight.Package;

namespace Sharplight.Samples;

/// <summary>
/// Writes the messages of a package operation (<see cref="PackageTools"/>) to a log, synchronously and in order; per-kernel precompile
/// updates (<see cref="PrecompileProgress.Kernels"/>) are left out.
/// </summary>
/// <param name="log">Receives each message.</param>
public sealed class PackageMessages(Action<string> log) : IProgress<PackageProgress>
{
    /// <inheritdoc/>
    public void Report(PackageProgress value)
    {
        if (value is not PrecompileProgress { Kernels: not null })
        {
            log(value.Message);
        }
    }
}
