using System.Globalization;
using System.Text;

namespace Sharplight.Bashkit;

/// <summary>
/// What one bashkit session holds, as its own shell reports it (<see cref="Commands"/>): the state a
/// <see cref="BashkitShell"/> carries into a new instance when it renews its session.
/// </summary>
internal sealed class SessionState
{
    /// <summary>Between the sections of a capture made in one run; neither bash text nor a bashkit path contains a NUL byte.</summary>
    public const string Separator = "\0\0";

    /// <summary>The sections of a capture: working directory, variables, functions, aliases, shopt options, umask, positional
    /// parameters, filesystem.</summary>
    public const int Sections = 8;

    private SessionState(string[] sections)
    {
        WorkingDirectory = sections[0].TrimEnd('\n');
        Variables = Units(sections[1], "declare ");
        Functions = sections[2];
        Aliases = sections[3];
        ShellOptions = Lines(sections[4]);
        Umask = sections[5].Trim();
        Arguments = sections[6].Trim() == "''" ? "" : sections[6].TrimEnd('\n');
        foreach (string record in sections[7].Split('\0', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] fields = record.Split('\t', 5);
            if (fields.Length == 5 && fields[0] is "d" or "f" or "l" && fields[3].StartsWith('/')
                && long.TryParse(fields[2], NumberStyles.None, CultureInfo.InvariantCulture, out long size))
            {
                Entries[fields[3]] = new SessionEntry(fields[0][0], fields[1], size, fields[3], fields[4]);
            }
        }
    }

    /// <summary>The working directory.</summary>
    public string WorkingDirectory { get; }

    /// <summary>The <c>declare -p</c> statements, one per variable.</summary>
    public IReadOnlyList<string> Variables { get; }

    /// <summary>The function definitions (<c>declare -f</c>).</summary>
    public string Functions { get; }

    /// <summary>The alias definitions (<c>alias -p</c>).</summary>
    public string Aliases { get; }

    /// <summary>The <c>shopt -s</c> / <c>shopt -u</c> statements of every option.</summary>
    public IReadOnlyList<string> ShellOptions { get; }

    /// <summary>The umask in octal.</summary>
    public string Umask { get; }

    /// <summary>The positional parameters, each quoted for reuse and preceded by a space.</summary>
    public string Arguments { get; }

    /// <summary>The filesystem by path.</summary>
    public Dictionary<string, SessionEntry> Entries { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// The commands of a capture, one per section in the constructor's order. The filesystem listing skips the virtual
    /// <c>/proc</c> and <c>/dev</c> and everything at <paramref name="skippedPaths"/> (host mounts, the capture's own file);
    /// without <paramref name="files"/> the last section stays empty. <c>builtin</c> / <c>command</c> keep functions of the
    /// same names out of it.
    /// </summary>
    public static string[] Commands(IEnumerable<string> skippedPaths, bool files)
    {
        var find = new StringBuilder("command find / -path /proc -prune -o -path /dev -prune -o ");
        foreach (string path in skippedPaths)
        {
            find.Append("-path ").Append(Quote(path.Length > 1 ? path.TrimEnd('/') : path)).Append(" -prune -o ");
        }

        find.Append("-printf '%y\\t%m\\t%s\\t%p\\t%l\\0'");
        return
        [
            "builtin pwd", "builtin declare -p", "builtin declare -f", "builtin alias -p", "builtin shopt -p", "builtin umask",
            "builtin printf ' %q' \"$@\"", files ? find.ToString() : "builtin true",
        ];
    }

    /// <summary>Reads a capture, or returns <see langword="null"/> when <paramref name="sections"/> are not a complete one.</summary>
    public static SessionState? Parse(string[] sections) =>
        sections.Length == Sections && sections[0].StartsWith('/') && sections[5].Trim().Length > 0 ? new SessionState(sections) : null;

    /// <summary><paramref name="text"/> as one bash word.</summary>
    public static string Quote(string text) => "'" + text.Replace("'", "'\\''", StringComparison.Ordinal) + "'";

    /// <summary>The name a <c>declare -p</c> statement declares, or an empty string.</summary>
    public static ReadOnlySpan<char> VariableName(string statement)
    {
        // declare -<flags> NAME[=value]
        var rest = statement.AsSpan();
        int flags = rest.IndexOf(" -", StringComparison.Ordinal);
        if (flags < 0)
        {
            return [];
        }

        rest = rest[(flags + 2)..];
        int space = rest.IndexOf(' ');
        if (space < 0)
        {
            return [];
        }

        rest = rest[(space + 1)..];
        int end = rest.IndexOfAny('=', ' ');
        return end < 0 ? rest : rest[..end];
    }

    private static string[] Lines(string text) => text.Split('\n', StringSplitOptions.RemoveEmptyEntries);

    /// <summary>Statements that start with <paramref name="prefix"/>; lines that do not (a value with a raw line break) belong to
    /// the statement before them.</summary>
    private static List<string> Units(string text, string prefix)
    {
        var units = new List<string>();
        foreach (string line in Lines(text))
        {
            if (units.Count > 0 && !line.StartsWith(prefix, StringComparison.Ordinal))
            {
                units[^1] += "\n" + line;
            }
            else
            {
                units.Add(line);
            }
        }

        return units;
    }
}
