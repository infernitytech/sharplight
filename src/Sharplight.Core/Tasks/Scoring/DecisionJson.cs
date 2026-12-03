using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Sharplight.Scoring;

/// <summary>
/// JSON text as the decision prompts hold it: compact (<c>,</c> and <c>:</c> without spaces), object keys sorted by code point, non-ASCII text
/// as is, floats as Python's <c>repr</c> — what Python's <c>json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=False)</c> and llama.cpp's
/// Jinja <c>tojson</c> over sorted keys write.
/// </summary>
internal static class DecisionJson
{
    private const int MaxDepth = 128;

    /// <summary>A string as is, any other value as its JSON text.</summary>
    public static string Text(JsonNode? value)
        => value is JsonValue v && v.GetValueKind() == JsonValueKind.String ? v.GetValue<string>() : Write(value);

    /// <summary>The JSON text of <paramref name="value"/>.</summary>
    public static string Write(JsonNode? value)
    {
        var sb = new StringBuilder();
        Write(sb, value, 0);
        return sb.ToString();
    }

    /// <summary>Whether <paramref name="value"/> is text, an object or an array.</summary>
    public static bool IsPayload(JsonNode? value) => value is JsonObject or JsonArray || (value is JsonValue v && v.GetValueKind() == JsonValueKind.String);

    private static void Write(StringBuilder sb, JsonNode? value, int depth)
    {
        if (depth >= MaxDepth)
        {
            throw new ArgumentException($"JSON is nested more than {MaxDepth} levels deep.");
        }

        switch (value)
        {
            case null:
                sb.Append("null");
                break;
            case JsonObject obj:
                sb.Append('{');
                bool first = true;
                foreach (var (key, item) in obj.OrderBy(p => p.Key, CodePointComparer.Instance))
                {
                    if (!first)
                    {
                        sb.Append(',');
                    }

                    first = false;
                    WriteString(sb, key);
                    sb.Append(':');
                    Write(sb, item, depth + 1);
                }

                sb.Append('}');
                break;
            case JsonArray array:
                sb.Append('[');
                for (int i = 0; i < array.Count; i++)
                {
                    if (i > 0)
                    {
                        sb.Append(',');
                    }

                    Write(sb, array[i], depth + 1);
                }

                sb.Append(']');
                break;
            case JsonValue v:
                WriteValue(sb, v);
                break;
        }
    }

    private static void WriteValue(StringBuilder sb, JsonValue v)
    {
        switch (v.GetValueKind())
        {
            case JsonValueKind.String:
                WriteString(sb, v.GetValue<string>());
                return;
            case JsonValueKind.True:
                sb.Append("true");
                return;
            case JsonValueKind.False:
                sb.Append("false");
                return;
            case JsonValueKind.Null:
                sb.Append("null");
                return;
        }

        // Numbers: integers stay integers, floats (a fraction or an exponent in the JSON text, or a C# float) are written as Python does.
        if (v.TryGetValue<JsonElement>(out var element))
        {
            string raw = element.GetRawText();
            if (raw.AsSpan().IndexOfAny('.', 'e', 'E') < 0 && long.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long l))
            {
                sb.Append(l.ToString(CultureInfo.InvariantCulture));
            }
            else
            {
                sb.Append(Float(element.GetDouble()));
            }

            return;
        }

        if (v.TryGetValue<double>(out double d))
        {
            sb.Append(Float(d));
        }
        else if (v.TryGetValue<float>(out float f))
        {
            sb.Append(Float(f));
        }
        else if (v.TryGetValue<decimal>(out decimal m))
        {
            sb.Append(Float((double)m));
        }
        else if (v.TryGetValue<long>(out long l))
        {
            sb.Append(l.ToString(CultureInfo.InvariantCulture));
        }
        else if (v.TryGetValue<ulong>(out ulong u))
        {
            sb.Append(u.ToString(CultureInfo.InvariantCulture));
        }
        else if (v.TryGetValue<int>(out int i))
        {
            sb.Append(i.ToString(CultureInfo.InvariantCulture));
        }
        else
        {
            sb.Append(v.ToJsonString());
        }
    }

    private static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"':
                    sb.Append("\\\"");
                    break;
                case '\\':
                    sb.Append("\\\\");
                    break;
                case '\b':
                    sb.Append("\\b");
                    break;
                case '\f':
                    sb.Append("\\f");
                    break;
                case '\n':
                    sb.Append("\\n");
                    break;
                case '\r':
                    sb.Append("\\r");
                    break;
                case '\t':
                    sb.Append("\\t");
                    break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }

                    break;
            }
        }

        sb.Append('"');
    }

    /// <summary>A float as Python's <c>repr</c>: the shortest round-trip digits, fixed notation from 1e-4 to below 1e16 (with ".0" when integral), else <c>1.5e+20</c>.</summary>
    internal static string Float(double value)
    {
        if (double.IsNaN(value))
        {
            return "NaN";
        }

        if (double.IsInfinity(value))
        {
            return value < 0 ? "-Infinity" : "Infinity";
        }

        if (value == 0)
        {
            return double.IsNegative(value) ? "-0.0" : "0.0";
        }

        // The round-trip form has the shortest digits; read its mantissa digits and decimal exponent.
        string shortest = Math.Abs(value).ToString("R", CultureInfo.InvariantCulture);
        string mantissa = shortest;
        int exp = 0;
        int e = shortest.IndexOfAny(['E', 'e']);
        if (e >= 0)
        {
            mantissa = shortest[..e];
            exp = int.Parse(shortest[(e + 1)..], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        }

        int point = mantissa.IndexOf('.');
        string digits = point < 0 ? mantissa : mantissa.Remove(point, 1);
        int intDigits = point < 0 ? mantissa.Length : point;
        int lead = 0;
        while (lead < digits.Length - 1 && digits[lead] == '0')
        {
            lead++;
        }

        // value = 0.digits × 10^(intDigits + exp); drop leading zeros (e.g. "0.0001").
        int decimalPoint = intDigits + exp - lead;
        digits = digits[lead..].TrimEnd('0');
        if (digits.Length == 0)
        {
            digits = "0";
        }

        int exp10 = decimalPoint - 1;
        var sb = new StringBuilder();
        if (value < 0)
        {
            sb.Append('-');
        }

        if (exp10 >= -4 && exp10 < 16)
        {
            if (decimalPoint <= 0)
            {
                sb.Append("0.").Append('0', -decimalPoint).Append(digits);
            }
            else if (decimalPoint >= digits.Length)
            {
                sb.Append(digits).Append('0', decimalPoint - digits.Length).Append(".0");
            }
            else
            {
                sb.Append(digits, 0, decimalPoint).Append('.').Append(digits, decimalPoint, digits.Length - decimalPoint);
            }
        }
        else
        {
            sb.Append(digits[0]);
            if (digits.Length > 1)
            {
                sb.Append('.').Append(digits, 1, digits.Length - 1);
            }

            sb.Append('e').Append(exp10 < 0 ? '-' : '+').Append(Math.Abs(exp10).ToString("00", CultureInfo.InvariantCulture));
        }

        return sb.ToString();
    }

    /// <summary>Orders strings by Unicode code point (UTF-8 byte order, as Python sorts keys), not by UTF-16 unit.</summary>
    private sealed class CodePointComparer : IComparer<string>
    {
        public static readonly CodePointComparer Instance = new();

        public int Compare(string? x, string? y)
        {
            if (x is null || y is null)
            {
                return x is null ? (y is null ? 0 : -1) : 1;
            }

            int n = Math.Min(x.Length, y.Length);
            for (int i = 0; i < n; i++)
            {
                char a = x[i];
                char b = y[i];
                if (a != b)
                {
                    // Surrogates (U+10000 and up) sort after U+E000-U+FFFF in code point order.
                    bool sa = char.IsSurrogate(a);
                    bool sb = char.IsSurrogate(b);
                    return sa == sb ? a.CompareTo(b) : sa ? 1 : -1;
                }
            }

            return x.Length.CompareTo(y.Length);
        }
    }
}
