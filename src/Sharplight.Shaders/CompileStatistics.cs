namespace Sharplight.Shaders;

/// <summary>Process-wide kernel compilation totals (kernels served from artifact sets or the artifact store are not compiled), see <see cref="SlangCompiler.Statistics"/>.</summary>
/// <param name="Compiled">Kernels compiled with Slang.</param>
/// <param name="CompileTime">Summed wall time of the Slang compilations (exceeds elapsed time when compiles run in parallel).</param>
internal sealed record CompileStatistics(int Compiled, TimeSpan CompileTime);
