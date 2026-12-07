using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Shaders;

/// <summary>
/// The embedded Slang kernel sources, extracted on first use to a content-addressed directory in a storage layout's cache folder
/// (<see cref="StorageLayout.ShaderSourcesDirectory"/>).
/// </summary>
internal static partial class KernelLibrary
{
    private const string Prefix = "Sharplight.Kernels.";
    private static readonly Lazy<EmbeddedSources> s_embedded = new(ReadEmbedded);
    private static readonly ConcurrentDictionary<string, Lazy<string>> s_extracted = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, string> s_closureHashes = new(StringComparer.Ordinal);

    /// <summary>Directory holding the extracted kernel sources.</summary>
    /// <param name="storage">The storage layout to extract to, or null for the one of this process.</param>
    public static string Extract(StorageLayout? storage)
    {
        // In the cache folder of the storage layout (portable, system or custom), so a portable install writes nothing elsewhere.
        var root = (storage ?? StorageLayout.Resolve(StorageEnvironment.Process)).ShaderSourcesDirectory;
        return s_extracted.GetOrAdd(Path.Combine(root, s_embedded.Value.Hash), directory => new(() => ExtractTo(directory))).Value;
    }

    /// <summary>
    /// The kernel library rewritten for <see cref="ShaderTarget.Wgsl"/> (<see cref="WgslSourceRewriter"/>), extracted beside the plain one
    /// (<c>&lt;hash&gt;-&lt;rewrite version&gt;</c>), so the files kernels include are rewritten too.
    /// </summary>
    /// <param name="storage">The storage layout, or null for the one of this process.</param>
    public static string ExtractWgsl(StorageLayout? storage)
    {
        var root = (storage ?? StorageLayout.Resolve(StorageEnvironment.Process)).ShaderSourcesDirectory;
        string dir = Path.Combine(root, s_embedded.Value.Hash + "-" + WgslSourceRewriter.Version);
        return s_extracted.GetOrAdd(dir, directory => new(() => ExtractTo(directory, (name, bytes) => name.EndsWith(".slang", StringComparison.Ordinal)
            ? Encoding.UTF8.GetBytes(WgslSourceRewriter.Rewrite(Encoding.UTF8.GetString(bytes), name == WgslSourceRewriter.PreludeFile))
            : bytes))).Value;
    }

    /// <summary>Text of a library file (read once: the files are embedded and never change during a process).</summary>
    public static string ReadSource(string file)
        => s_embedded.Value.Sources.TryGetValue(file, out var text) ? text : throw new FileNotFoundException($"The kernel library has no file '{file}'.", file);

    /// <summary>
    /// Content hash of a source text together with every library file it includes, directly or transitively, so that a
    /// kernel's cache key changes exactly when something it compiles against changes.
    /// </summary>
    /// <remarks>Only <c>#include "file"</c> directives pull library files in; the macros do not select other files.</remarks>
    public static string Digest(string source)
    {
        var names = new SortedSet<string>(StringComparer.Ordinal);
        foreach (Match match in IncludeDirective().Matches(source))
        {
            names.Add(match.Groups[1].Value);
        }

        var parts = names.Select(ClosureHash).Prepend(HashText(source));
        return string.Join(',', parts);
    }

    /// <summary><see cref="Digest"/> of a library file, computed once per process.</summary>
    public static string FileDigest(string file) => ClosureHash(file);

    private static string HashText(string text) => Convert.ToHexString(Sha256.HashData(Encoding.UTF8.GetBytes(text)))[..16].ToLowerInvariant();

    [GeneratedRegex(@"^\s*#\s*include\s+""([^""]+)""", RegexOptions.Multiline)]
    private static partial Regex IncludeDirective();

    /// <summary>Hash of a file's text combined with the closure hashes of the files it includes.</summary>
    private static string ClosureHash(string file)
    {
        if (s_closureHashes.TryGetValue(file, out var known))
        {
            return known;
        }

        if (!s_embedded.Value.Sources.TryGetValue(file, out var text))
        {
            return file + ":missing";
        }

        var sb = new StringBuilder(text);
        foreach (Match match in IncludeDirective().Matches(text))
        {
            sb.Append('\n').Append(ClosureHash(match.Groups[1].Value));
        }

        return s_closureHashes[file] = HashText(sb.ToString());
    }

    private static EmbeddedSources ReadEmbedded()
    {
        var asm = typeof(KernelLibrary).Assembly;
        var files = new SortedDictionary<string, byte[]>(StringComparer.Ordinal);
        foreach (var res in asm.GetManifestResourceNames().Where(n => n.StartsWith(Prefix, StringComparison.Ordinal)))
        {
            using var s = asm.GetManifestResourceStream(res)!;
            using var ms = new MemoryStream();
            s.CopyTo(ms);
            files[res[Prefix.Length..]] = ms.ToArray();
        }
        using var sha = Sha256.Create();
        foreach (var (k, v) in files)
        {
            sha.AppendData(Encoding.UTF8.GetBytes(k));
            sha.AppendData(v);
        }
        var hash = Convert.ToHexString(sha.GetHashAndReset())[..16].ToLowerInvariant();
        var sources = files.ToDictionary(kv => kv.Key, kv => Encoding.UTF8.GetString(kv.Value), StringComparer.Ordinal);
        return new EmbeddedSources(hash, files, sources);
    }

    private static string ExtractTo(string dir) => ExtractTo(dir, (_, bytes) => bytes);

    private static string ExtractTo(string dir, Func<string, byte[], byte[]> transform)
    {
        if (!Directory.Exists(dir))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(dir)!);
            var tmp = dir + "." + Environment.ProcessId;
            Directory.CreateDirectory(tmp);
            foreach (var (k, v) in s_embedded.Value.Files)
            {
                File.WriteAllBytes(Path.Combine(tmp, k), transform(k, v));
            }

            try
            {
                Directory.Move(tmp, dir);
            }
            catch (IOException)
            {
                // Another process won the race to create the same content-addressed directory.
                Directory.Delete(tmp, true);
            }
        }
        return dir;
    }

    private sealed record EmbeddedSources(string Hash, SortedDictionary<string, byte[]> Files, Dictionary<string, string> Sources);
}
