using Sharplight.Studio.Services.Precompile;

namespace Sharplight.Studio.ViewModels.Inspector;

/// <summary>
/// What the artifacts tab can do with the package on this machine (given by the library, which knows the devices and whether the model is
/// resident).
/// </summary>
/// <param name="Check">Checks the package's sets against this machine's devices.</param>
/// <param name="Prune">Removes the sets with the given ids, optionally compacting the file; returns what was done. Throws
/// <see cref="InvalidOperationException"/> when the package cannot be changed now (resident, being precompiled).</param>
/// <param name="Changed">Reads the changed package again (the library entry and the inspector, which checks it again).</param>
internal sealed record PackageArtifactActions(
    Func<CancellationToken, Task<PackageArtifactCheck>> Check,
    Func<IReadOnlySet<string>, bool, CancellationToken, Task<string>> Prune,
    Func<Task> Changed);
