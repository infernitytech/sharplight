namespace Sharplight.Metal;

/// <summary>Compiles one kernel's MSL into a metallib (<see cref="MetalToolchain.Compile"/>); null with <paramref name="error"/> when rejected.</summary>
/// <param name="source">The kernel's MSL.</param>
/// <param name="error">Why the compiler rejected it.</param>
/// <param name="cancellationToken">Cancels the compile.</param>
internal delegate byte[]? MetallibCompiler(string source, out string? error, CancellationToken cancellationToken);
