namespace Sharplight.Hip.Tests;

/// <summary>The outcome of a census run (<see cref="HipKernelCensus.Run"/>): the kernels and the compile error of each failed one.</summary>
/// <param name="Architecture">The AMD GPU architecture compiled for.</param>
/// <param name="Kernels">Every kernel compiled.</param>
/// <param name="Failures">The error message of each failed kernel.</param>
internal sealed record CensusResult(string Architecture, IReadOnlyList<CensusKernel> Kernels, IReadOnlyDictionary<CensusKernel, string> Failures);
