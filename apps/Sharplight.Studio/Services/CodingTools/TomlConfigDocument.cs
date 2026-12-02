using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// A TOML file edited line by line, so everything else in it (comments, order, formatting) stays as it is. Two kinds of keys:
/// <c>name</c> is a top-level <c>name = value</c> line (value = the raw TOML after <c>=</c>), <c>[table.name]</c> a whole table
/// (value = its body lines). Multi-line top-level values are not supported for the keys edited here.
/// </summary>
internal sealed partial class TomlConfigDocument : IConfigDocument
{
    private readonly List<string> _lines;
    private readonly string _newLine;

    private TomlConfigDocument(List<string> lines, string newLine)
    {
        _lines = lines;
        _newLine = newLine;
    }

    /// <summary>Splits <paramref name="text"/> into lines (null or empty: an empty file).</summary>
    public static TomlConfigDocument Parse(string? text)
    {
        text ??= "";
        var newLine = text.Contains("\r\n", StringComparison.Ordinal) ? "\r\n" : "\n";
        var lines = text.Replace("\r\n", "\n", StringComparison.Ordinal).Split('\n').ToList();
        if (lines.Count > 0 && lines[^1].Length == 0)
        {
            lines.RemoveAt(lines.Count - 1);
        }

        return new TomlConfigDocument(lines, newLine);
    }

    /// <summary>A TOML basic string of <paramref name="value"/>.</summary>
    public static string String(string value)
    {
        var builder = new StringBuilder("\"");
        foreach (var c in value)
        {
            builder.Append(c switch
            {
                '\\' => "\\\\",
                '"' => "\\\"",
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                _ when char.IsControl(c) => $"\\u{(int)c:X4}",
                _ => c.ToString(),
            });
        }

        return builder.Append('"').ToString();
    }

    /// <inheritdoc/>
    public string? Get(string key)
    {
        if (IsTable(key))
        {
            var (start, end) = FindTable(key);
            return start < 0 ? null : string.Join("\n", Body(start, end));
        }

        var line = FindTopLevel(key);
        return line < 0 ? null : TopLevelValue(_lines[line]);
    }

    /// <inheritdoc/>
    public void Set(string key, string? raw)
    {
        if (IsTable(key))
        {
            SetTable(key, raw);
            return;
        }

        var line = FindTopLevel(key);
        if (raw is null)
        {
            if (line >= 0)
            {
                _lines.RemoveAt(line);
            }
        }
        else if (line >= 0)
        {
            _lines[line] = $"{key} = {raw}";
        }
        else
        {
            // Top-level keys must come before the first table: the start of the file is always before it.
            _lines.Insert(0, $"{key} = {raw}");
        }
    }

    /// <inheritdoc/>
    public bool IsEmpty => _lines.All(line => line.Trim().Length == 0 || line.TrimStart().StartsWith('#'));

    /// <inheritdoc/>
    public string Text => _lines.Count == 0 ? "" : string.Join(_newLine, _lines) + _newLine;

    private static bool IsTable(string key) => key.StartsWith('[');

    private static string TableName(string key) => key.Trim('[', ']').Trim();

    private int FirstHeader()
    {
        for (var i = 0; i < _lines.Count; i++)
        {
            if (HeaderPattern().IsMatch(_lines[i]))
            {
                return i;
            }
        }

        return _lines.Count;
    }

    private int FindTopLevel(string key)
    {
        var end = FirstHeader();
        var pattern = new Regex($@"^\s*{Regex.Escape(key)}\s*=", RegexOptions.CultureInvariant);
        for (var i = 0; i < end; i++)
        {
            if (pattern.IsMatch(_lines[i]))
            {
                return i;
            }
        }

        return -1;
    }

    private static string TopLevelValue(string line)
    {
        var value = line[(line.IndexOf('=', StringComparison.Ordinal) + 1)..].Trim();
        return StripComment(value);
    }

    /// <summary>Drops a trailing <c># comment</c> outside strings.</summary>
    private static string StripComment(string value)
    {
        var quote = '\0';
        for (var i = 0; i < value.Length; i++)
        {
            var c = value[i];
            if (quote != '\0')
            {
                if (c == '\\' && quote == '"')
                {
                    i++;
                }
                else if (c == quote)
                {
                    quote = '\0';
                }
            }
            else if (c is '"' or '\'')
            {
                quote = c;
            }
            else if (c == '#')
            {
                return value[..i].TrimEnd();
            }
        }

        return value;
    }

    /// <summary>The header line of the table and the index after its last line (the next header or the end), or (-1, -1).</summary>
    private (int Start, int End) FindTable(string key)
    {
        var name = TableName(key);
        for (var i = 0; i < _lines.Count; i++)
        {
            var match = HeaderPattern().Match(_lines[i]);
            if (match.Success && match.Groups["array"].Length == 0 && NormalizeName(match.Groups["name"].Value) == name)
            {
                var end = i + 1;
                while (end < _lines.Count && !HeaderPattern().IsMatch(_lines[end]))
                {
                    end++;
                }

                return (i, end);
            }
        }

        return (-1, -1);
    }

    private static string NormalizeName(string name) => string.Join('.', name.Split('.').Select(part => part.Trim().Trim('"')));

    /// <summary>The table's lines after its header, without the blank lines that separate it from the next table.</summary>
    private List<string> Body(int start, int end)
    {
        while (end > start + 1 && _lines[end - 1].Trim().Length == 0)
        {
            end--;
        }

        return _lines.GetRange(start + 1, end - start - 1);
    }

    private void SetTable(string key, string? body)
    {
        var (start, end) = FindTable(key);
        var replacement = body is null ? [] : new List<string> { $"[{TableName(key)}]" }.Concat(body.Split('\n')).ToList();
        if (start >= 0)
        {
            // Keep the blank lines between this table and the next one.
            var bodyEnd = start + 1 + Body(start, end).Count;
            _lines.RemoveRange(start, bodyEnd - start);
            if (body is null)
            {
                // Drop the blank lines the table leaves behind: before the next table when one already precedes it, or at the end.
                while (start < _lines.Count && _lines[start].Trim().Length == 0 && (start == 0 || _lines[start - 1].Trim().Length == 0))
                {
                    _lines.RemoveAt(start);
                }

                if (start >= _lines.Count)
                {
                    while (_lines.Count > 0 && _lines[^1].Trim().Length == 0)
                    {
                        _lines.RemoveAt(_lines.Count - 1);
                    }
                }

                return;
            }

            _lines.InsertRange(start, replacement);
            return;
        }

        if (body is null)
        {
            return;
        }

        if (_lines.Count > 0 && _lines[^1].Trim().Length != 0)
        {
            _lines.Add("");
        }

        _lines.AddRange(replacement);
    }

    [GeneratedRegex(@"^\s*\[(?<array>\[)?\s*(?<name>[^\[\]]+?)\s*\]\]?\s*(#.*)?$", RegexOptions.CultureInvariant)]
    private static partial Regex HeaderPattern();
}
