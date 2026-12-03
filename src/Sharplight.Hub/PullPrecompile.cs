using Sharplight.Package;

namespace Sharplight.Hub;

/// <summary>
/// What a pulled package is precompiled for, and how (<see cref="PackageTools.PrecompileAsync"/>): e.g. every device of the given execution
/// providers (<see cref="PrecompileTarget.AllDevices"/>).
/// </summary>
/// <param name="Targets">The targets; unavailable providers and providers without precompilable code are skipped.</param>
/// <param name="Options">Context length, batch size and tiers; use the values the model will run with.</param>
/// <param name="Progress">Receives the stage of each provider and device (<see cref="PrecompileProgress"/>) and messages, or <see langword="null"/>.</param>
public sealed record PullPrecompile(IReadOnlyList<PrecompileTarget> Targets, PrecompileOptions Options, IProgress<PackageProgress>? Progress = null);
