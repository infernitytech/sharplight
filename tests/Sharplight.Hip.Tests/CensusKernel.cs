namespace Sharplight.Hip.Tests;

/// <summary>A kernel of the census (<see cref="HipKernelCensus"/>): library file (or generated source name), entry point, source and macros.</summary>
/// <param name="File">The kernel file (<c>matmul.slang</c>) or the generated source's name.</param>
/// <param name="Entry">The entry point.</param>
/// <param name="Source">The Slang source.</param>
/// <param name="Macros">The macros it was compiled with.</param>
/// <param name="Dump">The dump file it came from.</param>
internal sealed record CensusKernel(string File, string Entry, string Source, IReadOnlyDictionary<string, string> Macros, string Dump);
