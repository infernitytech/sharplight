using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.Shaders;

/// <summary>
/// Rewrites a kernel of the library (or generated kernel source) for <see cref="ShaderTarget.Wgsl"/> (#2093): WGSL has no pointers into
/// storage memory, no 64-bit and no 8- / 16-bit integers, so pointer types become the emulated <c>SlPtr&lt;E&gt;</c> of
/// <c>wgsl_ptr.slang</c> (a storage buffer slot and a byte offset), pointer casts and dereferences become its constructor and
/// subscript, the wide and narrow integer types become 32-bit ones, and the entry point's <c>uniform</c> parameter struct becomes a
/// read-only storage buffer at binding 0 (the layout the Vulkan provider writes as push constants). The rewrite is textual: it
/// understands the kernel library's conventions (pointer types of the scalar / vector types below, casts in front of a primary
/// expression), not Slang in general. What it does not cover fails in Slang with the kernel's name.
/// </summary>
internal static partial class WgslSourceRewriter
{
    /// <summary>Version of the rewrite, part of every WGSL cache key and of the rewritten library's folder.</summary>
    public const string Version = "wgsl-rewrite-11";

    /// <summary>The library file every rewritten source includes first.</summary>
    public const string PreludeFile = "wgsl_ptr.slang";

    private static readonly Dictionary<string, string> s_elementTypes = new(StringComparer.Ordinal)
    {
        ["float"] = "float",
        ["float2"] = "float2",
        ["float3"] = "float3",
        ["float4"] = "float4",
        ["uint"] = "uint",
        ["unsigned"] = "uint",
        ["uint2"] = "uint2",
        ["uint3"] = "uint3",
        ["uint4"] = "uint4",
        ["int"] = "int",
        ["int2"] = "int2",
        ["int4"] = "int4",
        ["uint8_t"] = "SlU8",
        ["char"] = "SlI8",
        ["int8_t"] = "SlI8",
        ["uint16_t"] = "SlU16",
        ["int16_t"] = "SlI16",
        ["int64_t"] = "SlI64",
        ["uint64_t"] = "SlU64",
        ["half"] = "SlF16",
        ["float16_t"] = "SlF16",
        ["half2"] = "SlF16x2",
        ["half4"] = "SlF16x4",
    };

    /// <summary>Rewrites <paramref name="source"/> (a whole file: library file or generated kernel).</summary>
    /// <param name="source">Slang source.</param>
    /// <param name="isPrelude">True for <see cref="PreludeFile"/> itself, which is left as it is.</param>
    public static string Rewrite(string source, bool isPrelude = false)
    {
        if (isPrelude)
        {
            return source;
        }

        string s = StripComments(source);
        s = RewriteCasts(s);
        s = PointerType().Replace(s, m => $"SlPtr<{s_elementTypes[m.Groups["t"].Value]}>{(m.Groups["sp"].Length > 0 ? " " : "")}");
        s = RewriteNamedPointerTypes(s);
        s = RewriteDereferences(s);
        s = Nullptr().Replace(s, "SlNull()");
        s = RewriteAtomics(s);
        s = RewriteEntryParameters(s);
        // `uint64_t(x)` (#2482): an SlAddr when x is a pointer or an address (its slot stays a constant through integer arithmetic),
        // the 32-bit value of a number otherwise (wgsl_ptr.slang's sl_u64 overloads).
        s = U64Conversion().Replace(s, "sl_u64(");
        s = WideInts().Replace(s, m => m.Value.StartsWith('u') ? "uint" : "int");
        s = RewriteLiterals(s);
        s = FirstLane().Replace(s, "sl_wave_is_first_lane()");
        var sb = new StringBuilder(s.Length + 128);
        sb.Append("#include \"").Append(PreludeFile).Append("\"\n");
        sb.Append(s);
        return sb.ToString();
    }

    // Pointer types spelled with a type-valued kernel macro or a type alias (#2141): `RAW* x;` (nonzero.slang, RAW=uint8_t) becomes
    // `SlPtr<SL_PTR_ELEM(RAW)> x;`, whose element type wgsl_ptr.slang's SL_PE_<type> macros pick after the preprocessor expanded RAW.
    // Only declarations in the library's spelling: an upper-case name of two or more characters (not a template parameter `T*`) with
    // the star attached, a declared name after it, at the start of a member, parameter or statement (`A * b` and `(K*n)` stay
    // multiplications). A `typealias X = <type>;` of a known element type also gets `typealias SL_PE_X = <element>;`, so a name that is not a macro (state16.slang's STATE_T) resolves through it.
    private static string RewriteNamedPointerTypes(string s)
    {
        s = NamedPointerType().Replace(s, m => $"{m.Groups["pre"].Value}SlPtr<SL_PTR_ELEM({m.Groups["t"].Value})>{m.Groups["sp"].Value}");
        return ElementTypeAlias().Replace(s, m => m.Value + $" typealias SL_PE_{m.Groups["name"].Value} = {s_elementTypes[m.Groups["t"].Value]};");
    }

    /// <summary>64-bit integer literals (<c>144ull</c>, <c>-1ll</c>) as 32-bit ones; also applied to the values of a kernel's macros.</summary>
    public static string RewriteLiterals(string text) => WideLiteral().Replace(text, m => m.Groups["n"].Value + (m.Groups["u"].Success ? "u" : ""));

    // Comments out (their text holds pointer-like words), line breaks kept so Slang's line numbers stay those of the library file.
    private static string StripComments(string s)
    {
        var sb = new StringBuilder(s.Length);
        int i = 0;
        while (i < s.Length)
        {
            if (s[i] == '/' && i + 1 < s.Length && s[i + 1] == '/')
            {
                int end = s.IndexOf('\n', i);
                i = end < 0 ? s.Length : end;
            }
            else if (s[i] == '/' && i + 1 < s.Length && s[i + 1] == '*')
            {
                int end = s.IndexOf("*/", i + 2, StringComparison.Ordinal);
                end = end < 0 ? s.Length : end + 2;
                foreach (char c in s.AsSpan(i, end - i))
                {
                    if (c == '\n')
                    {
                        sb.Append('\n');
                    }
                }

                i = end;
            }
            else
            {
                sb.Append(s[i]);
                i++;
            }
        }

        return sb.ToString();
    }

    // `(T*)` / `(const T *)` casts: replaced with `SlPtr<E>(operand)`, where the operand is the primary expression after the cast.
    private static string RewriteCasts(string s)
    {
        var sb = new StringBuilder(s.Length + 256);
        int pos = 0;
        while (true)
        {
            var m = PointerCast().Match(s, pos);
            if (!m.Success)
            {
                sb.Append(s, pos, s.Length - pos);
                return sb.ToString();
            }

            sb.Append(s, pos, m.Index - pos);
            int end = PrimaryEnd(s, m.Index + m.Length);
            string operand = s[(m.Index + m.Length)..end];
            if (operand.Trim().Length == 0)
            {
                // Not a cast (e.g. a declaration in a template argument): leave it to the type rewrite.
                sb.Append(m.Value);
                pos = m.Index + m.Length;
                continue;
            }

            // The operand may itself start with a cast: rewrite it first.
            string inner = RewriteCasts(operand);
            sb.Append("SlPtr<").Append(s_elementTypes[m.Groups["t"].Value]).Append(">(").Append(inner.Trim()).Append(')');
            pos = end;
        }
    }

    // Unary `*x` (x a primary expression) after an operator, an opening bracket, a separator or `return`: becomes `(x)[0]`.
    private static string RewriteDereferences(string s)
    {
        var sb = new StringBuilder(s.Length + 64);
        int i = 0;
        while (i < s.Length)
        {
            char c = s[i];
            if (c == '/' && i + 1 < s.Length && (s[i + 1] == '/' || s[i + 1] == '*'))
            {
                int end = s[i + 1] == '/' ? s.IndexOf('\n', i) : s.IndexOf("*/", i + 2, StringComparison.Ordinal);
                end = end < 0 ? s.Length : s[i + 1] == '/' ? end : end + 2;
                sb.Append(s, i, end - i);
                i = end;
                continue;
            }

            if (c == '*' && IsUnaryPosition(s, i) && i + 1 < s.Length && s[i + 1] != '=' && s[i + 1] != '/')
            {
                int start = i + 1;
                int end = PrimaryEnd(s, start);
                string operand = s[start..end].Trim();
                if (operand.Length > 0 && (char.IsLetter(operand[0]) || operand[0] is '_' or '('))
                {
                    sb.Append('(').Append(RewriteDereferences(operand)).Append(")[0]");
                    i = end;
                    continue;
                }
            }

            sb.Append(c);
            i++;
        }

        return sb.ToString();
    }

    private static int LineStart(string s, int index)
    {
        return s.LastIndexOf('\n', index) + 1;
    }

    [GeneratedRegex(@"^\s*#\s*define\s+\w+\([^()]*\)$")]
    private static partial Regex MacroHead();

    private static bool IsUnaryPosition(string s, int star)
    {
        int j = star - 1;
        while (j >= 0 && s[j] is ' ' or '\t')
        {
            j--;
        }

        if (j < 0)
        {
            return true;
        }

        char p = s[j];
        if (p == ')' && MacroHead().IsMatch(s.AsSpan(LineStart(s, j), j + 1 - LineStart(s, j))))
        {
            // `#define STORE(ptr, value) *(ptr) = (value)`: the star opens the macro body. `#define W(c) * ((c) < D ? w[c] : 0.0)`, a
            // factor spliced into an expression (a space after the star), is a multiplication.
            return star + 1 < s.Length && s[star + 1] == '(';
        }

        if (p is '=' or '(' or ',' or ';' or '{' or '}' or '+' or '-' or '/' or '!' or '?' or ':' or '&' or '|' or '<' or '>' or '[' or '\n' or '*' or '%' or '^' or '~')
        {
            // `a++ * b`, `x-- * y` are binary; so is `>` closing a template argument list, which kernels do not multiply after.
            if ((p == '+' || p == '-') && j > 0 && s[j - 1] == p)
            {
                return false;
            }

            // Line starts: only when the line holds nothing else before the star (a statement `*p = v;`).
            return p != '*' && p != '>';
        }

        int k = j;
        while (k >= 0 && (char.IsLetterOrDigit(s[k]) || s[k] == '_'))
        {
            k--;
        }

        return s.AsSpan(k + 1, j - k) is "return";
    }

    /// <summary>The end of the primary expression starting at <paramref name="start"/> (leading spaces skipped): an identifier or a
    /// parenthesized expression, followed by member accesses, subscripts and calls.</summary>
    private static int PrimaryEnd(string s, int start)
    {
        int i = start;
        while (i < s.Length && s[i] is ' ' or '\t')
        {
            i++;
        }

        if (i >= s.Length)
        {
            return start;
        }

        if (s[i] == '(')
        {
            i = MatchingClose(s, i, '(', ')');
        }
        else if (char.IsLetterOrDigit(s[i]) || s[i] == '_')
        {
            int nameStart = i;
            while (i < s.Length && (char.IsLetterOrDigit(s[i]) || s[i] == '_' || s[i] == ':'))
            {
                i++;
            }

            // The rewritten casts' `SlPtr<E>(...)`.
            if (s.AsSpan(nameStart, i - nameStart) is "SlPtr" && i < s.Length && s[i] == '<')
            {
                i = MatchingClose(s, i, '<', '>');
            }
        }
        else
        {
            return start;
        }

        while (i < s.Length)
        {
            if (s[i] == '.' && i + 1 < s.Length && (char.IsLetter(s[i + 1]) || s[i + 1] == '_'))
            {
                i++;
                while (i < s.Length && (char.IsLetterOrDigit(s[i]) || s[i] == '_'))
                {
                    i++;
                }
            }
            else if (s[i] == '[')
            {
                i = MatchingClose(s, i, '[', ']');
            }
            else if (s[i] == '(')
            {
                i = MatchingClose(s, i, '(', ')');
            }
            else
            {
                break;
            }
        }

        return i;
    }

    private static int MatchingClose(string s, int open, char o, char c)
    {
        int depth = 0;
        for (int i = open; i < s.Length; i++)
        {
            if (s[i] == o)
            {
                depth++;
            }
            else if (s[i] == c && --depth == 0)
            {
                return i + 1;
            }
        }

        return s.Length;
    }

    // `InterlockedOp(target, value[, original])`: WGSL atomics need atomic-typed memory. A target in a `groupshared uint` variable makes
    // the variable `Atomic<uint>` (every access becomes load / store / op); a target through a pointer `q[i]` becomes
    // `sl_atomic_op(q, i, value)` of wgsl_ptr.slang.
    private static string RewriteAtomics(string s)
    {
        var shared = new HashSet<string>(StringComparer.Ordinal);
        foreach (Match call in AtomicCall().Matches(s))
        {
            int argsEnd = MatchingClose(s, call.Index + call.Length - 1, '(', ')');
            var args = SplitArguments(s[(call.Index + call.Length)..(argsEnd - 1)]);
            string target = args.Count > 0 ? args[0].Trim() : "";
            var name = LeadingIdentifier().Match(target);
            if (name.Success && SharedDeclaration(name.Value).IsMatch(s))
            {
                shared.Add(name.Value);
            }
        }

        var sb = new StringBuilder(s.Length + 256);
        int pos = 0;
        while (AtomicCall().Match(s, pos) is { Success: true } call)
        {
            int argsEnd = MatchingClose(s, call.Index + call.Length - 1, '(', ')');
            var args = SplitArguments(s[(call.Index + call.Length)..(argsEnd - 1)]);
            sb.Append(s, pos, call.Index - pos);
            string op = call.Groups["op"].Value.ToLowerInvariant();
            if (args.Count is < 2 or > 3 || op is "compareexchange" or "compareandexchange")
            {
                sb.Append(s, call.Index, argsEnd - call.Index);
                pos = argsEnd;
                continue;
            }

            string target = args[0].Trim();
            string value = args[1].Trim();
            string assign = args.Count == 3 ? args[2].Trim() + " = " : "";
            var name = LeadingIdentifier().Match(target);
            if (name.Success && shared.Contains(name.Value))
            {
                sb.Append(assign).Append(target).Append('.').Append(op).Append('(').Append(value).Append(')');
            }
            else if (target.EndsWith(']'))
            {
                int open = target.LastIndexOf('[');
                int depth = 0;
                for (int i = target.Length - 1; i >= 0; i--)
                {
                    depth += target[i] == ']' ? 1 : target[i] == '[' ? -1 : 0;
                    if (depth == 0)
                    {
                        open = i;
                        break;
                    }
                }

                sb.Append(assign).Append("sl_atomic_").Append(op).Append('(').Append(target[..open]).Append(", uint(")
                    .Append(target[(open + 1)..^1]).Append("), ").Append(value).Append(')');
            }
            else
            {
                sb.Append(s, call.Index, argsEnd - call.Index);
            }

            pos = argsEnd;
        }

        sb.Append(s, pos, s.Length - pos);
        s = sb.ToString();
        foreach (string name in shared)
        {
            s = SharedDeclaration(name).Replace(s, m => m.Value.Replace("uint", "Atomic<uint>", StringComparison.Ordinal));
            s = RewriteSharedAccesses(s, name);
        }

        return s;
    }

    // Plain accesses of an atomic groupshared variable: `x[i] = v` → `x[i].store(v)`, `x[i] += v` → `x[i].add(v)`, reads → `x[i].load()`
    // (also inside the stored value: `x[i] += x[j]` → `x[i].add(x[j].load())`).
    private static string RewriteSharedAccesses(string s, string name)
    {
        var sb = new StringBuilder(s.Length + 256);
        int pos = 0;
        var identifier = new Regex(@"\b" + Regex.Escape(name) + @"\b");
        while (identifier.Match(s, pos) is { Success: true } m)
        {
            sb.Append(s, pos, m.Index - pos);
            int end = m.Index + m.Length;
            if (end < s.Length && s[end] == '[')
            {
                end = MatchingClose(s, end, '[', ']');
            }

            string access = s[m.Index..end];
            int next = end;
            while (next < s.Length && s[next] is ' ' or '\t')
            {
                next++;
            }

            bool declaration = s.AsSpan(0, m.Index).TrimEnd().EndsWith("Atomic<uint>", StringComparison.Ordinal);
            if (declaration || (next < s.Length && s[next] == '.'))
            {
                sb.Append(access);
                pos = end;
                continue;
            }

            string? op = next + 1 < s.Length && s[next + 1] == '=' ? s[next] switch { '+' => "add", '|' => "or", '&' => "and", '-' => "sub", _ => null } : null;
            if (next < s.Length && s[next] == '=' && (next + 1 >= s.Length || s[next + 1] != '='))
            {
                int stmtEnd = StatementEnd(s, next + 1);
                sb.Append(access).Append(".store(").Append(RewriteSharedAccesses(s[(next + 1)..stmtEnd].Trim(), name)).Append(')');
                pos = stmtEnd;
            }
            else if (op is not null)
            {
                int stmtEnd = StatementEnd(s, next + 2);
                sb.Append(access).Append('.').Append(op).Append('(').Append(RewriteSharedAccesses(s[(next + 2)..stmtEnd].Trim(), name)).Append(')');
                pos = stmtEnd;
            }
            else
            {
                sb.Append(access).Append(".load()");
                pos = end;
            }
        }

        sb.Append(s, pos, s.Length - pos);
        return sb.ToString();
    }

    // The `;` (or closing bracket) ending the expression that starts at `start`, at bracket depth 0.
    private static int StatementEnd(string s, int start)
    {
        int depth = 0;
        for (int i = start; i < s.Length; i++)
        {
            char c = s[i];
            if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}')
            {
                if (depth == 0)
                {
                    return i;
                }

                depth--;
            }
            else if ((c == ';' || c == ',') && depth == 0)
            {
                return i;
            }
        }

        return s.Length;
    }

    private static List<string> SplitArguments(string args)
    {
        var parts = new List<string>();
        int depth = 0;
        int start = 0;
        for (int i = 0; i < args.Length; i++)
        {
            char c = args[i];
            if (c is '(' or '[' or '{')
            {
                depth++;
            }
            else if (c is ')' or ']' or '}')
            {
                depth--;
            }
            else if (c == ',' && depth == 0)
            {
                parts.Add(args[start..i]);
                start = i + 1;
            }
        }

        parts.Add(args[start..]);
        return parts;
    }

    private static Regex SharedDeclaration(string name) => new(@"\bgroupshared\s+uint\s+" + Regex.Escape(name) + @"\b");

    // `void main(..., uniform Params p)` → `void main(...)` with `const Params p = sl_params_<n>.Load<Params>(0);` as the first statement
    // and `[[vk::binding(0, 0)]] ByteAddressBuffer sl_params_<n>;` in front of the entry point's attributes. A byte address buffer, not a
    // structured one: Slang reads the struct member by member into a plain struct (packed: 8-byte pointers, then 4-byte scalars), while a
    // struct read from a structured buffer keeps its buffer layout type, whose members Slang passes by pointer to the pointer accessors,
    // which wgpu's shader compiler (naga) cannot translate to SPIR-V.
    private static string RewriteEntryParameters(string s)
    {
        int n = 0;
        while (true)
        {
            var m = UniformParameter().Match(s);
            if (!m.Success)
            {
                return s;
            }

            string type = m.Groups["type"].Value;
            string name = m.Groups["name"].Value;
            string global = "sl_params_" + type + "_" + n.ToString(CultureInfo.InvariantCulture);
            n++;
            int body = s.IndexOf('{', m.Index + m.Length);
            if (body < 0)
            {
                return s;
            }

            var sb = new StringBuilder(s.Length + 128);
            int declAt = EntryStart(s, m.Index);
            sb.Append(s, 0, declAt);
            sb.Append("[[vk::binding(0, 0)]] ByteAddressBuffer ").Append(global).Append(";\n");
            sb.Append(s, declAt, m.Index - declAt);
            sb.Append(')');
            sb.Append(s, m.Index + m.Length, body + 1 - (m.Index + m.Length));
            sb.Append(" const ").Append(type).Append(' ').Append(name).Append(" = ").Append(global).Append(".Load<").Append(type).Append(">(0);");
            sb.Append(s, body + 1, s.Length - body - 1);
            s = sb.ToString();
        }
    }

    // The first attribute line (`[shader(...)]`, `[numthreads(...)]`) above the entry point's signature, or the signature's line.
    private static int EntryStart(string s, int signatureAt)
    {
        int lineStart = s.LastIndexOf('\n', Math.Max(0, signatureAt - 1)) + 1;
        while (lineStart > 0)
        {
            int prevStart = s.LastIndexOf('\n', Math.Max(0, lineStart - 2)) + 1;
            string prev = s[prevStart..(lineStart - 1)].Trim();
            if (prev.StartsWith('[') && !prev.StartsWith("[[vk::binding", StringComparison.Ordinal))
            {
                lineStart = prevStart;
            }
            else
            {
                break;
            }
        }

        // The signature may span lines: go back to the line holding the return type.
        int sig = s.LastIndexOf('(', signatureAt);
        int sigLine = sig < 0 ? lineStart : s.LastIndexOf('\n', Math.Max(0, sig - 1)) + 1;
        return Math.Min(lineStart, sigLine);
    }

    [GeneratedRegex(@"\(\s*(?:const\s+)?(?<t>float[234]?|uint[234]?|int[24]?|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint64_t|int64_t|char|half[24]?|float16_t)\s*\*\s*\)")]
    private static partial Regex PointerCast();

    [GeneratedRegex(@"\b(?<t>float[234]?|uint[234]?|int[24]?|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint64_t|int64_t|char|half[24]?|float16_t)(?<sp>\s*)\*(?=\s*[A-Za-z_>,)])")]
    private static partial Regex PointerType();

    [GeneratedRegex(@"(?<pre>(?:^|[{;(,])[ \t]*(?:const[ \t]+)?)\b(?<t>[A-Z][A-Z0-9_]+)\*(?<sp>[ \t]+)(?=[A-Za-z_][A-Za-z_0-9]*\s*[;,)=])", RegexOptions.Multiline)]
    private static partial Regex NamedPointerType();

    [GeneratedRegex(@"\btypealias\s+(?<name>[A-Za-z_][A-Za-z_0-9]*)\s*=\s*(?<t>float[234]?|uint[234]?|int[24]?|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint64_t|int64_t|char|half[24]?|float16_t)\s*;")]
    private static partial Regex ElementTypeAlias();

    [GeneratedRegex(@"\b(?<n>(?:0[xX][0-9A-Fa-f]+)|[0-9]+)(?<u>[uU])?(?:ll|LL)\b")]
    private static partial Regex WideLiteral();

    [GeneratedRegex(@"\bInterlocked(?<op>Add|Max|Min|Or|And|Xor|Exchange|CompareExchange)\s*\(")]
    private static partial Regex AtomicCall();

    [GeneratedRegex(@"^[A-Za-z_][A-Za-z_0-9]*")]
    private static partial Regex LeadingIdentifier();

    [GeneratedRegex(@"\bWaveIsFirstLane\s*\(\s*\)")]
    private static partial Regex FirstLane();

    [GeneratedRegex(@"\bnullptr\b")]
    private static partial Regex Nullptr();

    [GeneratedRegex(@"\buint64_t\s*\(")]
    private static partial Regex U64Conversion();

    [GeneratedRegex(@"\b(?:uint64_t|int64_t|uint8_t|int8_t|uint16_t|int16_t)\b")]
    private static partial Regex WideInts();

    [GeneratedRegex(@"(?<comma>,)?\s*\buniform\s+(?<type>[A-Za-z_][A-Za-z_0-9]*)\s+(?<name>[A-Za-z_][A-Za-z_0-9]*)\s*\)")]
    private static partial Regex UniformParameter();
}
