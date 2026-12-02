using System.Collections.Concurrent;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Metal;

/// <summary>
/// Metallibs (AIR) in the Metal provider's portable code (#648): next to each kernel's MSL (<c>kernel/&lt;hash&gt;</c>) the code tier may
/// hold its metallib (<c>metallib/&lt;hash&gt;</c>, same hash), compiled offline by <see cref="MetalToolchain"/>. A load then creates the
/// kernel's library with <c>newLibraryWithData</c> instead of <c>newLibraryWithSource</c>, which skips Metal's front-end compiler (the
/// part the binary archive does not cover). Metallibs are GPU-independent (any Apple GPU from <see cref="MetalToolchain.DeploymentTarget"/>
/// on), so they share the content-addressed code tier with the MSL; the MSL stays, for kernels without one, OS versions that refuse
/// the AIR, and <c>SHARPLIGHT_MTL_FAST_MATH=1</c> (metallibs are compiled with fast math off).
/// </summary>
internal static class MetalLibraries
{
    /// <summary>Key prefix of a kernel's metallib in the code tier.</summary>
    public const string KeyPrefix = "metallib/";

    /// <summary>The metallib key of the kernel with cache key <paramref name="kernelCacheKey"/> (without <see cref="SlangCompiler.KernelKeyPrefix"/>).</summary>
    public static string KeyOf(string kernelCacheKey) => KeyPrefix + kernelCacheKey;

    /// <summary>The metallib key of the MSL entry <paramref name="kernelKey"/> (<c>kernel/&lt;hash&gt;</c>).</summary>
    public static string KeyOfEntry(string kernelKey) => KeyOf(kernelKey[SlangCompiler.KernelKeyPrefix.Length..]);

    /// <summary>Whether loads use stored metallibs: they are compiled with fast math off, and <c>SHARPLIGHT_MTL_METALLIB=0</c> turns them off.</summary>
    public static bool UsedAtLoad => DiagnosticSwitches.Metallibs && !DiagnosticSwitches.FastMath;

    /// <summary>
    /// The metallib stored next to the MSL entry <paramref name="kernelKey"/> in <paramref name="portable"/>, or null when there is none,
    /// it is empty or loads do not use metallibs (<see cref="UsedAtLoad"/>).
    /// </summary>
    /// <remarks>
    /// Typed as a nullable on purpose: <c>found ? stored : null</c> would convert the <c>null</c> to an empty
    /// <see cref="ReadOnlyMemory{T}"/> (through the implicit conversion from <c>byte[]</c>), so every kernel without a metallib got an
    /// empty one, which Metal refused and <c>RejectedMetallibs</c> counted (#669).
    /// </remarks>
    public static ReadOnlyMemory<byte>? Find(PortableCodeSet portable, string kernelKey)
    {
        if (!UsedAtLoad || !portable.Entries.TryGetValue(KeyOfEntry(kernelKey), out var stored) || stored.IsEmpty)
        {
            return null;
        }

        return stored;
    }

    /// <summary>
    /// <paramref name="portable"/> with a metallib for each of its kernels: the one stored with the model (<paramref name="stored"/>), else
    /// one <paramref name="compile"/> builds (null = no toolchain: only stored ones are added). Kernels the compiler rejects keep only
    /// their MSL (reported through <paramref name="log"/>). Compiles run in parallel.
    /// </summary>
    /// <param name="portable">The MSL of the model's kernels.</param>
    /// <param name="stored">Looks a key up in the sets stored with the model.</param>
    /// <param name="compile">Compiles one kernel's MSL to a metallib (null with an error when rejected), or null.</param>
    /// <param name="log">Receives one line per rejected kernel, or null.</param>
    /// <param name="cancellationToken">Cancels between kernels (and kills a running compiler).</param>
    public static PortableCodeSet AddTo(PortableCodeSet portable, Func<string, ReadOnlyMemory<byte>?> stored,
        MetallibCompiler? compile, Action<string>? log, CancellationToken cancellationToken)
    {
        var kernels = portable.Entries.Keys.Where(k => k.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Order(StringComparer.Ordinal).ToList();
        if (kernels.Count == 0 || DiagnosticSwitches.FastMath)
        {
            return portable;
        }

        var entries = new Dictionary<string, ReadOnlyMemory<byte>>(portable.Entries, StringComparer.Ordinal);
        int reused = portable.ReusedEntries;
        var missing = new List<string>();
        foreach (string kernel in kernels)
        {
            string key = KeyOfEntry(kernel);
            if (entries.ContainsKey(key))
            {
                continue;
            }

            if (stored(key) is { IsEmpty: false } data)
            {
                entries[key] = data;
                reused++;
            }
            else
            {
                missing.Add(kernel);
            }
        }

        if (compile is not null && missing.Count > 0)
        {
            var built = new ConcurrentDictionary<string, byte[]>(StringComparer.Ordinal);
            LoadThreads.ForEachAsync(missing, Environment.ProcessorCount, kernel =>
            {
                string source = System.Text.Encoding.UTF8.GetString(portable.Entries[kernel].Span);
                if (compile(source, out string? error, cancellationToken) is { } library)
                {
                    built[KeyOfEntry(kernel)] = library;
                }
                else
                {
                    log?.Invoke($"[mtl] no metallib for {kernel}: {error}");
                }
            }, cancellationToken).GetAwaiter().GetResult();
            cancellationToken.ThrowIfCancellationRequested();
            foreach (var (key, library) in built)
            {
                entries[key] = library;
            }
        }

        return entries.Count == portable.Entries.Count ? portable : new PortableCodeSet(portable.Provider, portable.Descriptor, entries, reused);
    }
}
