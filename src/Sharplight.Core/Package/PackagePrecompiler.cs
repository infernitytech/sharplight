namespace Sharplight.Package;

/// <summary>
/// Precompiles a package through the two-stage contract of the execution providers and stores the result in the package
/// (<see cref="ModelPackage.AddArtifacts"/>: appended in place, crash-safe, without rewriting the weights). Behind
/// <see cref="PackageTools.PrecompileAsync"/>, which documents the contract.
/// </summary>
internal static class PackagePrecompiler
{
    /// <summary>Compiles every target in one session and writes what they produced in one append.</summary>
    public static async Task<PackagePrecompileResult> PrecompileAsync(string packagePath, IEnumerable<PrecompileTarget> targets, PrecompileOptions? options,
        IProgress<PackageProgress>? progress, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(targets);
        var list = targets.ToList();
        foreach (var target in list)
        {
            ArgumentNullException.ThrowIfNull(target);
        }

        using var session = new PrecompileSession(packagePath, options ?? new PrecompileOptions(), progress, cancellationToken);
        foreach (var target in list)
        {
            await target.CompileAsync(session).ConfigureAwait(false);
        }

        return session.Store();
    }
}
