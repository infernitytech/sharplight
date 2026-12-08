using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Shaders;

namespace Sharplight.Hip.Tests;

/// <summary>
/// The kernel census of the HIP provider (#2034): every Slang kernel a kernel dump holds (<c>SHARPLIGHT_DUMP_KERNELS</c> of any provider's
/// run: one <c>&lt;file&gt;_&lt;entry&gt;_&lt;key&gt;.slang</c> per kernel, its macros on the first line) is compiled again for an AMD GPU
/// architecture (Slang's CUDA C++, <see cref="HipPrelude"/>, hiprtc) against the current kernel library, and the failures are counted by
/// their first error. Kernels written in CUDA C++ (<c>.cu</c>) are not Slang kernels and not counted.
/// </summary>
internal static partial class HipKernelCensus
{
    /// <summary>
    /// Reads the Slang kernels of a dump directory, at most <paramref name="perEntry"/> per file and entry point (0: all), and of those
    /// every <paramref name="shards"/>-th one starting at <paramref name="shard"/> (hiprtc compiles one kernel at a time per process, so
    /// a full census runs as several processes).
    /// </summary>
    public static IReadOnlyList<CensusKernel> ReadDumps(string directory, int perEntry, int shard = 0, int shards = 1)
    {
        int index = 0;
        var kernels = new List<CensusKernel>();
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(directory, "*.slang").Order(StringComparer.Ordinal))
        {
            if (Parse(path) is not { } kernel)
            {
                continue;
            }

            string group = kernel.File + ":" + kernel.Entry;
            counts[group] = counts.GetValueOrDefault(group) + 1;
            if ((perEntry <= 0 || counts[group] <= perEntry) && index++ % shards == shard)
            {
                kernels.Add(kernel);
            }
        }

        return kernels;
    }

    /// <summary>Parses one dumped kernel, or returns null when its entry point cannot be found.</summary>
    public static CensusKernel? Parse(string path)
    {
        string text = File.ReadAllText(path);
        int newline = text.IndexOf('\n');
        const string MacroLine = "// macros: ";
        if (newline < 0 || !text.StartsWith(MacroLine, StringComparison.Ordinal))
        {
            return null;
        }

        var macros = ParseMacros(text[MacroLine.Length..newline]);
        string source = text[(newline + 1)..];
        string stem = Path.GetFileNameWithoutExtension(path);
        // <file>_<entry>_<12 hex digits of the key>: the entry is the one of KERNEL_<ENTRY> for library files, else the longest suffix
        // that the source declares as a function.
        string withoutKey = stem[..stem.LastIndexOf('_')];
        string? entry = null;
        string? file = null;
        for (int i = withoutKey.IndexOf('_'); i > 0; i = withoutKey.IndexOf('_', i + 1))
        {
            string candidate = withoutKey[(i + 1)..];
            if (macros.ContainsKey("KERNEL_" + candidate.ToUpperInvariant()) || Regex.IsMatch(source, @"\bvoid\s+" + Regex.Escape(candidate) + @"\s*\("))
            {
                entry = candidate;
                file = withoutKey[..i];
                break;
            }
        }

        if (entry is null || file is null)
        {
            return null;
        }

        // Library kernels compile against today's library text; generated sources (elementwise groups, ...) as dumped.
        string name = file + ".slang";
        try
        {
            source = KernelLibrary.ReadSource(name);
        }
        catch (FileNotFoundException)
        {
        }

        return new CensusKernel(name, entry, source, macros, Path.GetFileName(path));
    }

    /// <summary>Compiles every kernel for <paramref name="architecture"/> and returns the failures by kernel.</summary>
    public static CensusResult Run(IReadOnlyList<CensusKernel> kernels, string architecture, CancellationToken cancellationToken)
    {
        using var compiler = new SlangCompiler(new HiprtcTranslator(architecture));
        var failures = new ConcurrentDictionary<CensusKernel, string>();
        var compiled = kernels.Select(k => (Kernel: k, Code: compiler.Compile(k.File, k.Source, k.Entry, ShaderTarget.HipCode, k.Macros, null, cancellationToken))).ToList();
        foreach (var (kernel, code) in compiled)
        {
            try
            {
                _ = code.Code;
            }
            catch (KernelCompilationException e)
            {
                failures[kernel] = e.Message;
            }
        }

        return new CensusResult(architecture, kernels, failures);
    }

    /// <summary>The first error of a compile failure without file names, line numbers and numbers in identifiers, to group failures by.</summary>
    public static string Cause(string message)
    {
        string stage = message.Contains("hiprtc rejected", StringComparison.Ordinal) ? "hiprtc" : message.Contains("HIP provider does not take", StringComparison.Ordinal) ? "cuda-only" : "slang";
        string line = message.Split('\n').FirstOrDefault(l => l.Contains("error", StringComparison.Ordinal)) ?? message.Split('\n')[0];
        line = SourcePosition().Replace(line, "");
        line = Digits().Replace(line, "N");
        return stage + ": " + line.Trim()[..Math.Min(line.Trim().Length, 200)];
    }

    /// <summary>Markdown report: totals, failures by cause and by kernel entry.</summary>
    public static string Report(CensusResult result)
    {
        var text = new StringBuilder();
        int failed = result.Failures.Count;
        text.AppendLine($"## {result.Architecture}: {result.Kernels.Count - failed} of {result.Kernels.Count} kernels compile, {failed} fail");
        text.AppendLine();
        text.AppendLine("| Failures | Cause | Example |");
        text.AppendLine("| ---: | --- | --- |");
        foreach (var group in result.Failures.GroupBy(f => Cause(f.Value)).OrderByDescending(g => g.Count()))
        {
            text.AppendLine($"| {group.Count()} | `{group.Key.Replace("|", "\\|", StringComparison.Ordinal).Replace("`", "'", StringComparison.Ordinal)}` | {group.First().Key.Dump} |");
        }

        text.AppendLine();
        text.AppendLine("| Kernel | Failed | Of |");
        text.AppendLine("| --- | ---: | ---: |");
        foreach (var group in result.Kernels.GroupBy(k => k.File + ":" + k.Entry).OrderBy(g => g.Key, StringComparer.Ordinal))
        {
            int groupFailed = group.Count(result.Failures.ContainsKey);
            if (groupFailed > 0)
            {
                text.AppendLine($"| {group.Key} | {groupFailed} | {group.Count()} |");
            }
        }

        return text.ToString();
    }

    /// <summary>One tab-separated line per kernel: architecture, dump file, kernel, <c>ok</c> or the failure's <see cref="Cause"/>.</summary>
    public static IEnumerable<string> Lines(CensusResult result)
        => result.Kernels.Select(k => string.Join('\t', result.Architecture, k.Dump, k.File + ":" + k.Entry,
            result.Failures.TryGetValue(k, out var message) ? Cause(message).Replace('\t', ' ') : "ok"));

    private static Dictionary<string, string> ParseMacros(string line)
    {
        // NAME=VALUE pairs separated by spaces; a value with spaces (an initializer list) continues in the tokens without '='.
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        string? last = null;
        foreach (string token in line.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = token.IndexOf('=');
            if (eq > 0 && MacroName().IsMatch(token[..eq]))
            {
                last = token[..eq];
                macros[last] = token[(eq + 1)..];
            }
            else if (last is not null)
            {
                macros[last] += " " + token;
            }
        }

        return macros;
    }

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z0-9_]*$")]
    private static partial Regex MacroName();

    [GeneratedRegex(@"[\w./-]*\.(hip|slang|cu|h)(:\d+)*(\(\d+\))?:?")]
    private static partial Regex SourcePosition();

    [GeneratedRegex(@"\d+")]
    private static partial Regex Digits();
}
