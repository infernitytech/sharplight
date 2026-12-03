using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Gemma 4's value notation (#703), which its chat template writes for tool-call arguments and tool declarations:
/// strings between <c>&lt;|"|&gt;</c> delimiters (no escapes), bare object keys, and otherwise JSON-like numbers, booleans,
/// <c>null</c>, objects and arrays without whitespace. <see cref="ToJson"/> converts it to JSON (as llama.cpp's
/// <c>gemma4_to_json</c>); the reader is lenient with keys the model quotes (<c>&lt;|"|&gt;</c>, <c>"</c> or <c>'</c>), JSON strings
/// and whitespace between tokens.
/// </summary>
internal static class Gemma4Values
{
    /// <summary>The string delimiter, a single token in Gemma 4's vocabulary.</summary>
    public const string Quote = "<|\"|>";

    private static readonly JsonWriterOptions Compact = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    /// <summary>Converts one value in Gemma 4 notation to compact JSON.</summary>
    /// <param name="text">The value text (surrounding whitespace is ignored).</param>
    /// <param name="json">The JSON text, or null when <paramref name="text"/> is not exactly one value.</param>
    /// <returns>Whether the text was one valid value.</returns>
    public static bool TryToJson(string text, out string? json)
    {
        ArgumentNullException.ThrowIfNull(text);
        json = null;
        using var stream = new MemoryStream();
        using (var writer = new Utf8JsonWriter(stream, Compact))
        {
            int i = 0;
            if (!new Reader(text, writer).Value(ref i, 0))
            {
                return false;
            }

            SkipWhitespace(text, ref i);
            if (i != text.Length)
            {
                return false;
            }
        }

        json = Encoding.UTF8.GetString(stream.ToArray());
        return true;
    }

    /// <summary>Converts one value in Gemma 4 notation to compact JSON.</summary>
    /// <param name="text">The value text.</param>
    /// <returns>The JSON text.</returns>
    /// <exception cref="FormatException">The text is not exactly one value.</exception>
    public static string ToJson(string text)
        => TryToJson(text, out var json) ? json! : throw new FormatException("Not a value in Gemma 4 notation.");

    /// <summary>
    /// Parses one tool-call block as written between <c>&lt;|tool_call&gt;</c> and <c>&lt;tool_call|&gt;</c>:
    /// <c>call:NAME{key:value,...}</c>.
    /// </summary>
    /// <param name="block">The block text without its markers.</param>
    /// <param name="call">The call with JSON arguments.</param>
    /// <returns>Whether the block is a valid call.</returns>
    public static bool TryParseCall(string block, out ParsedCall call)
    {
        ArgumentNullException.ThrowIfNull(block);
        call = default;
        var s = block.Trim();
        if (!s.StartsWith("call:", StringComparison.Ordinal))
        {
            return false;
        }

        int brace = s.IndexOf('{', StringComparison.Ordinal);
        if (brace < 0)
        {
            return false;
        }

        string name = s[5..brace].Trim();
        if (name.Length == 0 || !TryToJson(s[brace..], out var json) || json![0] != '{')
        {
            return false;
        }

        call = new ParsedCall(name, json);
        return true;
    }

    /// <summary>Writes <paramref name="json"/> in Gemma 4 notation, as the chat template's <c>format_argument</c> with bare keys does (keys sorted case-insensitively).</summary>
    /// <param name="json">A JSON value.</param>
    /// <returns>The Gemma 4 text.</returns>
    internal static string FromJson(JsonElement json)
    {
        var sb = new StringBuilder();
        Write(json, sb);
        return sb.ToString();
    }

    private static void Write(JsonElement value, StringBuilder sb)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.String:
                sb.Append(Quote).Append(value.GetString()).Append(Quote);
                break;
            case JsonValueKind.Object:
            {
                sb.Append('{');
                bool first = true;
                foreach (var p in value.EnumerateObject().OrderBy(p => p.Name.ToLowerInvariant(), StringComparer.Ordinal))
                {
                    if (!first)
                    {
                        sb.Append(',');
                    }

                    first = false;
                    sb.Append(p.Name).Append(':');
                    Write(p.Value, sb);
                }

                sb.Append('}');
                break;
            }

            case JsonValueKind.Array:
            {
                sb.Append('[');
                bool first = true;
                foreach (var item in value.EnumerateArray())
                {
                    if (!first)
                    {
                        sb.Append(',');
                    }

                    first = false;
                    Write(item, sb);
                }

                sb.Append(']');
                break;
            }

            default:
                sb.Append(value.GetRawText());
                break;
        }
    }

    private static void SkipWhitespace(string s, ref int i)
    {
        while (i < s.Length && char.IsWhiteSpace(s[i]))
        {
            i++;
        }
    }

    /// <summary>Recursive-descent reader writing JSON as it goes.</summary>
    private readonly struct Reader(string s, Utf8JsonWriter w)
    {
        private const int MaxDepth = 64;

        public bool Value(ref int i, int depth)
        {
            SkipWhitespace(s, ref i);
            if (i >= s.Length || depth > MaxDepth)
            {
                return false;
            }

            if (s.AsSpan(i).StartsWith(Quote, StringComparison.Ordinal))
            {
                if (!Delimited(ref i, out var str))
                {
                    return false;
                }

                w.WriteStringValue(str);
                return true;
            }

            switch (s[i])
            {
                case '{':
                    return Object(ref i, depth);
                case '[':
                    return Array(ref i, depth);
                case '"':
                {
                    if (!JsonString(ref i, out var str))
                    {
                        return false;
                    }

                    w.WriteStringValue(str);
                    return true;
                }

                default:
                    return Scalar(ref i);
            }
        }

        private bool Object(ref int i, int depth)
        {
            i++;
            w.WriteStartObject();
            SkipWhitespace(s, ref i);
            if (i < s.Length && s[i] == '}')
            {
                i++;
                w.WriteEndObject();
                return true;
            }

            while (true)
            {
                SkipWhitespace(s, ref i);
                if (!Key(ref i, out var key))
                {
                    return false;
                }

                SkipWhitespace(s, ref i);
                if (i >= s.Length || s[i] != ':')
                {
                    return false;
                }

                i++;
                w.WritePropertyName(key);
                if (!Value(ref i, depth + 1))
                {
                    return false;
                }

                SkipWhitespace(s, ref i);
                if (i >= s.Length)
                {
                    return false;
                }

                if (s[i] == ',')
                {
                    i++;
                    continue;
                }

                if (s[i] != '}')
                {
                    return false;
                }

                i++;
                w.WriteEndObject();
                return true;
            }
        }

        private bool Array(ref int i, int depth)
        {
            i++;
            w.WriteStartArray();
            SkipWhitespace(s, ref i);
            if (i < s.Length && s[i] == ']')
            {
                i++;
                w.WriteEndArray();
                return true;
            }

            while (true)
            {
                if (!Value(ref i, depth + 1))
                {
                    return false;
                }

                SkipWhitespace(s, ref i);
                if (i >= s.Length)
                {
                    return false;
                }

                if (s[i] == ',')
                {
                    i++;
                    continue;
                }

                if (s[i] != ']')
                {
                    return false;
                }

                i++;
                w.WriteEndArray();
                return true;
            }
        }

        private bool Key(ref int i, out string key)
        {
            key = "";
            if (i >= s.Length)
            {
                return false;
            }

            if (s.AsSpan(i).StartsWith(Quote, StringComparison.Ordinal))
            {
                return Delimited(ref i, out key);
            }

            if (s[i] == '"')
            {
                return JsonString(ref i, out key);
            }

            if (s[i] == '\'')
            {
                int close = s.IndexOf('\'', i + 1);
                if (close < 0)
                {
                    return false;
                }

                key = s[(i + 1)..close];
                i = close + 1;
                return true;
            }

            int start = i;
            while (i < s.Length && s[i] is not (':' or '}' or ',' or '{' or '[' or ']'))
            {
                i++;
            }

            key = s[start..i].Trim();
            return key.Length > 0;
        }

        private bool Delimited(ref int i, out string text)
        {
            int start = i + Quote.Length;
            int close = s.IndexOf(Quote, start, StringComparison.Ordinal);
            text = "";
            if (close < 0)
            {
                return false;
            }

            text = s[start..close];
            i = close + Quote.Length;
            return true;
        }

        private bool JsonString(ref int i, out string text)
        {
            text = "";
            int j = i + 1;
            while (j < s.Length && s[j] != '"')
            {
                j += s[j] == '\\' ? 2 : 1;
            }

            if (j >= s.Length)
            {
                return false;
            }

            try
            {
                using var d = JsonDocument.Parse(s.AsMemory(i, j + 1 - i));
                text = d.RootElement.GetString() ?? "";
            }
            catch (JsonException)
            {
                return false;
            }

            i = j + 1;
            return true;
        }

        /// <summary>A number, <c>true</c>, <c>false</c> or <c>null</c>; any other bare word up to a delimiter is taken as a string.</summary>
        private bool Scalar(ref int i)
        {
            int start = i;
            while (i < s.Length && s[i] is not (',' or '}' or ']'))
            {
                i++;
            }

            string word = s[start..i].Trim();
            switch (word)
            {
                case "":
                    return false;
                case "true":
                    w.WriteBooleanValue(true);
                    return true;
                case "false":
                    w.WriteBooleanValue(false);
                    return true;
                case "null":
                    w.WriteNullValue();
                    return true;
            }

            if (IsJsonNumber(word))
            {
                w.WriteRawValue(word);
            }
            else if (word.Contains(Quote, StringComparison.Ordinal) || word.Contains('{') || word.Contains('['))
            {
                return false;
            }
            else
            {
                w.WriteStringValue(word);
            }

            return true;
        }

        private static bool IsJsonNumber(string word)
        {
            if (!double.TryParse(word, NumberStyles.Float, CultureInfo.InvariantCulture, out _))
            {
                return false;
            }

            try
            {
                using var d = JsonDocument.Parse(word);
                return d.RootElement.ValueKind == JsonValueKind.Number;
            }
            catch (JsonException)
            {
                return false;
            }
        }
    }
}
