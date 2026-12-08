using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// Rewrites a kernel's WGSL <c>switch</c> statements as <c>if</c> / <c>else if</c> chains (#2147), the last pass before the pipeline is
/// created (after <see cref="WgslSlotSpecialization"/>, which reads the slot switches).
/// </summary>
/// <remarks>
/// <para>Every emulated pointer access dispatches over its buffer slot with a <c>switch</c> (Kernels/wgsl_ptr.slang). SwiftShader (Chrome's
/// CPU WebGPU adapter, <c>--use-webgpu-adapter=swiftshader</c>) needs memory that grows exponentially with the number of switches that
/// produce a value (the slot loads) inside one loop: compiled as Slang emits them (all 9 slots of <c>wgsl_sg4_s9</c>, atomic access),
/// rope_row (15 slot loads in its loop), the matvecs and the attention kernels of SmolLM2-135M grew Chrome's GPU process past ~13 GB
/// and killed it (exit code 133) while their pipelines were created; as <c>if</c> chains they take 0.15-5.4 s. A launch's own WGSL
/// (unused slots dropped, plain access) did not reach that point for SmolLM2 even with its switches kept, so the pass guards kernels
/// that bind many slots or keep atomic access. The rewrite is exact: WGSL cases do not fall through, so a switch whose case bodies
/// contain no <c>break</c> (which would leave the switch, not an enclosing loop, and would change meaning inside an <c>if</c>) runs the
/// same body as the chain; the selector must be a plain name or literal (it is evaluated once per case).</para>
/// <para>A switch of another shape stays as it is. <c>SHARPLIGHT_WEBGPU_SWITCH_CHAINS=0</c> turns the pass off (A/B).</para>
/// </remarks>
internal static partial class WgslSwitchLowering
{
    /// <summary>Rewrites every switch of <paramref name="wgsl"/> it can as an if / else chain.</summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="rewritten">The number of switches rewritten.</param>
    /// <returns>The rewritten WGSL, or <paramref name="wgsl"/> when it has no switch of that shape.</returns>
    public static string Apply(string wgsl, out int rewritten)
    {
        rewritten = 0;
        return wgsl.Contains("switch", StringComparison.Ordinal) ? Rewrite(wgsl, ref rewritten) : wgsl;
    }

    private static string Rewrite(string text, ref int rewritten)
    {
        var sb = new StringBuilder(text.Length);
        int copied = 0;
        int at = 0;
        while (true)
        {
            Match m = SwitchKeyword().Match(text, at);
            if (!m.Success)
            {
                break;
            }

            int open = text.IndexOf('{', m.Index + m.Length);
            int close = open < 0 ? -1 : ClosingBrace(text, open);
            if (close < 0)
            {
                break;
            }

            string selector = text[(m.Index + m.Length)..open].Trim();
            string body = Rewrite(text[(open + 1)..close], ref rewritten);
            string? chain = Chain(selector, body, Indentation(text, m.Index));
            sb.Append(text, copied, m.Index - copied);
            if (chain is null)
            {
                sb.Append(text, m.Index, open + 1 - m.Index).Append(body).Append('}');
            }
            else
            {
                sb.Append(chain);
                rewritten++;
            }

            copied = close + 1;
            at = close + 1;
        }

        sb.Append(text, copied, text.Length - copied);
        return sb.ToString();
    }

    // The if / else chain of a switch with this selector and clause text (its inner switches already rewritten), or null for another shape.
    private static string? Chain(string selector, string clauses, string indent)
    {
        if (selector.Length > 1 && selector[0] == '(' && ClosingParenthesis(selector, 0) == selector.Length - 1)
        {
            selector = selector[1..^1].Trim();
        }

        if (!PlainSelector().IsMatch(selector))
        {
            return null;
        }

        var cases = new List<(List<string> Values, string Body)>();
        string? fallback = null;
        int i = 0;
        while (true)
        {
            i = SkipSpace(clauses, i);
            if (i >= clauses.Length)
            {
                break;
            }

            bool isDefault;
            if (IsWord(clauses, i, "case"))
            {
                isDefault = false;
                i += 4;
            }
            else if (IsWord(clauses, i, "default"))
            {
                isDefault = true;
                i += 7;
            }
            else
            {
                return null;
            }

            int labelEnd = i;
            while (labelEnd < clauses.Length && clauses[labelEnd] is not ('{' or '}' or ':'))
            {
                labelEnd++;
            }

            if (labelEnd >= clauses.Length || clauses[labelEnd] == '}')
            {
                return null;
            }

            string label = clauses[i..labelEnd].Trim();
            i = labelEnd;
            if (clauses[i] == ':')
            {
                i = SkipSpace(clauses, i + 1);
            }

            if (i >= clauses.Length || clauses[i] != '{')
            {
                return null;
            }

            int end = ClosingBrace(clauses, i);
            if (end < 0)
            {
                return null;
            }

            string block = clauses[i..(end + 1)];
            if (BreakStatement().IsMatch(block))
            {
                return null;
            }

            i = end + 1;
            if (isDefault)
            {
                if (label.Length != 0 || fallback is not null)
                {
                    return null;
                }

                fallback = block;
                continue;
            }

            var values = label.Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries).ToList();
            if (values.Count == 0 || values.Any(v => v == "default" || !PlainSelector().IsMatch(v)))
            {
                return null;
            }

            cases.Add((values, block));
        }

        if (cases.Count == 0)
        {
            return fallback ?? "{\n" + indent + "}";
        }

        var sb = new StringBuilder();
        for (int c = 0; c < cases.Count; c++)
        {
            if (c > 0)
            {
                sb.Append('\n').Append(indent).Append("else ");
            }

            sb.Append("if (").Append(string.Join(" || ", cases[c].Values.Select(v => $"{selector} == {v}"))).Append(")\n")
                .Append(indent).Append(cases[c].Body);
        }

        if (fallback is not null)
        {
            sb.Append('\n').Append(indent).Append("else\n").Append(indent).Append(fallback);
        }

        return sb.ToString();
    }

    private static bool IsWord(string text, int at, string word) =>
        string.CompareOrdinal(text, at, word, 0, word.Length) == 0
        && (at + word.Length >= text.Length || !(char.IsLetterOrDigit(text[at + word.Length]) || text[at + word.Length] == '_'));

    private static int SkipSpace(string text, int at)
    {
        while (at < text.Length)
        {
            if (char.IsWhiteSpace(text[at]))
            {
                at++;
            }
            else if (at + 1 < text.Length && text[at] == '/' && text[at + 1] == '/')
            {
                int nl = text.IndexOf('\n', at);
                at = nl < 0 ? text.Length : nl + 1;
            }
            else
            {
                break;
            }
        }

        return at;
    }

    // The whitespace before the statement at `at` on its line.
    private static string Indentation(string text, int at)
    {
        int start = at;
        while (start > 0 && text[start - 1] is ' ' or '\t')
        {
            start--;
        }

        return start > 0 && text[start - 1] != '\n' ? "" : text[start..at];
    }

    // The matching '}' of the brace at `open`, or -1.
    private static int ClosingBrace(string text, int open)
    {
        int depth = 0;
        for (int i = open; i < text.Length; i++)
        {
            if (text[i] == '{')
            {
                depth++;
            }
            else if (text[i] == '}' && --depth == 0)
            {
                return i;
            }
        }

        return -1;
    }

    private static int ClosingParenthesis(string text, int open)
    {
        int depth = 0;
        for (int i = open; i < text.Length; i++)
        {
            if (text[i] == '(')
            {
                depth++;
            }
            else if (text[i] == ')' && --depth == 0)
            {
                return i;
            }
        }

        return -1;
    }

    [GeneratedRegex(@"\bswitch\b")]
    private static partial Regex SwitchKeyword();

    [GeneratedRegex(@"\bbreak\b")]
    private static partial Regex BreakStatement();

    // A name, a literal (1u, 2i, 3) or a typed literal (u32(4), i32(-5)): evaluating it several times is free and has no effect.
    [GeneratedRegex(@"^(?:[A-Za-z_][A-Za-z0-9_]*|-?\d+[iu]?|(?:u32|i32)\(\s*-?\d+[iu]?\s*\))$")]
    private static partial Regex PlainSelector();
}
