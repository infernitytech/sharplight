using System.Globalization;
using System.Text;

namespace Sharplight.Hip;

/// <summary>
/// The declaration index of the HIP prelude (<c>Prelude/hip_prelude.index</c>, written by <c>tools/hip/make-hip-prelude.py</c>, #2078):
/// every top-level declaration of Slang's part with the names it defines and refers to. <see cref="Select"/> keeps what a kernel
/// reaches: declarations defining a name the kernel, the epilogue or another kept declaration uses, operator overloads whose prelude
/// names are all kept, and every preprocessor conditional (so the kept text stays balanced). hiprtc parsed the whole ~8,700-line
/// prelude in every kernel (~0.13 s of ~0.3 s per kernel); a kernel's selection is typically ~1,500 lines. Thread-safe.
/// </summary>
internal sealed class HipPreludeIndex
{
    private readonly string[] _lines;
    private readonly bool[] _conditional;
    private readonly int[] _owner;
    private readonly HipPreludeDeclaration[] _declarations;
    private readonly Dictionary<string, int>.AlternateLookup<ReadOnlySpan<char>> _names;
    private readonly int[][] _definedBy;
    private readonly int[] _operators;
    private readonly int[] _always;
    private readonly int[] _roots;

    /// <param name="prelude">The prelude text the index describes.</param>
    /// <param name="index">The index text.</param>
    /// <exception cref="FormatException">The index does not describe the prelude.</exception>
    public HipPreludeIndex(string prelude, string index)
    {
        _lines = prelude.Split('\n');
        _conditional = [.. _lines.Select(IsConditional)];
        _owner = new int[_lines.Length];
        Array.Fill(_owner, -1);
        var names = new Dictionary<string, int>(StringComparer.Ordinal);
        var declarations = new List<HipPreludeDeclaration>();
        int[] roots = [];
        foreach (string line in index.Split('\n'))
        {
            if (line.Length == 0 || line.StartsWith('#'))
            {
                continue;
            }

            string[] fields = line.Split(' ');
            if (fields[0] == "roots" && fields.Length == 2)
            {
                roots = Ids(fields[1], names);
                continue;
            }

            if (fields.Length != 5)
            {
                throw new FormatException($"Malformed HIP prelude index line: {line}");
            }

            int first = int.Parse(fields[0], CultureInfo.InvariantCulture);
            int count = int.Parse(fields[1], CultureInfo.InvariantCulture);
            if (first < 0 || count <= 0 || first + count > _lines.Length)
            {
                throw new FormatException($"HIP prelude index line outside the prelude: {line}");
            }

            bool always = fields[2] == "*";
            int[]? conditions = fields[3] switch
            {
                "-" => null,
                "*" => [],
                var list => Ids(list, names),
            };
            for (int i = first; i < first + count; i++)
            {
                _owner[i] = declarations.Count;
            }

            declarations.Add(new HipPreludeDeclaration(first, count, always, always ? [] : Ids(fields[2], names), conditions, Ids(fields[4], names)));
        }

        _declarations = [.. declarations];
        _roots = roots;
        var definedBy = new List<int>[names.Count];
        for (int d = 0; d < _declarations.Length; d++)
        {
            foreach (int key in _declarations[d].Keys)
            {
                (definedBy[key] ??= []).Add(d);
            }
        }

        _definedBy = [.. definedBy.Select(list => list?.ToArray() ?? [])];
        _operators = [.. Enumerable.Range(0, _declarations.Length).Where(d => _declarations[d].Conditions is not null)];
        _always = [.. Enumerable.Range(0, _declarations.Length).Where(d => _declarations[d].Always)];
        _names = names.GetAlternateLookup<ReadOnlySpan<char>>();
    }

    /// <summary>Number of declarations in the index.</summary>
    public int Count => _declarations.Length;

    /// <summary>
    /// The prelude with only the declarations <paramref name="kernel"/> reaches (other lines blank, so line numbers stay those of the
    /// whole prelude). The kernel's names are every identifier in it, comments included (a name too many only keeps a declaration).
    /// </summary>
    /// <param name="kernel">The kernel's own text (the source without Slang's prelude).</param>
    public string Select(ReadOnlySpan<char> kernel)
    {
        var reached = new bool[_definedBy.Length];
        var kept = new bool[_declarations.Length];
        var pending = new Stack<int>(_roots);
        foreach (int d in _always)
        {
            Keep(d, kept, pending);
        }

        foreach (var range in Identifiers(kernel))
        {
            if (_names.TryGetValue(kernel[range], out int id))
            {
                pending.Push(id);
            }
        }

        bool changed = true;
        while (changed)
        {
            while (pending.TryPop(out int id))
            {
                if (reached[id])
                {
                    continue;
                }

                reached[id] = true;
                foreach (int d in _definedBy[id])
                {
                    Keep(d, kept, pending);
                }
            }

            changed = false;
            foreach (int d in _operators)
            {
                if (!kept[d] && _declarations[d].Conditions!.All(c => reached[c]))
                {
                    Keep(d, kept, pending);
                    changed = true;
                }
            }
        }

        var text = new StringBuilder();
        for (int i = 0; i < _lines.Length; i++)
        {
            if (i > 0)
            {
                text.Append('\n');
            }

            int owner = _owner[i];
            if (owner < 0 || kept[owner] || _conditional[i])
            {
                text.Append(_lines[i]);
            }
        }

        return text.ToString();
    }

    /// <summary>The ranges of the C identifiers in <paramref name="text"/> (not the letters of numbers such as <c>0x1fu</c> or <c>1e-5f</c>).</summary>
    internal static List<Range> Identifiers(ReadOnlySpan<char> text)
    {
        var ranges = new List<Range>();
        int i = 0;
        while (i < text.Length)
        {
            char c = text[i];
            if (char.IsAsciiLetter(c) || c == '_')
            {
                int start = i;
                while (i < text.Length && (char.IsAsciiLetterOrDigit(text[i]) || text[i] == '_'))
                {
                    i++;
                }

                ranges.Add(start..i);
            }
            else if (char.IsAsciiDigit(c))
            {
                while (i < text.Length && (char.IsAsciiLetterOrDigit(text[i]) || text[i] is '_' or '.'))
                {
                    i++;
                }
            }
            else
            {
                i++;
            }
        }

        return ranges;
    }

    private void Keep(int declaration, bool[] kept, Stack<int> pending)
    {
        if (kept[declaration])
        {
            return;
        }

        kept[declaration] = true;
        foreach (int r in _declarations[declaration].References)
        {
            pending.Push(r);
        }
    }

    private static int[] Ids(string list, Dictionary<string, int> names)
    {
        if (list == "-")
        {
            return [];
        }

        return [.. list.Split(',').Select(name => names.TryGetValue(name, out int id) ? id : names[name] = names.Count)];
    }

    private static bool IsConditional(string line)
    {
        var text = line.AsSpan().TrimStart();
        if (!text.StartsWith('#'))
        {
            return false;
        }

        text = text[1..].TrimStart();
        return text.StartsWith("if", StringComparison.Ordinal) || text.StartsWith("else", StringComparison.Ordinal)
            || text.StartsWith("elif", StringComparison.Ordinal) || text.StartsWith("endif", StringComparison.Ordinal);
    }
}
