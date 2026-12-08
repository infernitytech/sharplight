using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// Specializes a kernel's WGSL for one launch's buffer slots (#2132): <see cref="ConstantSlots"/> makes the slot of each pointer argument a
/// constant, and <see cref="Apply"/> turns slots into read-only storage.
/// </summary>
/// <remarks>
/// <para>Constant slots: every emulated pointer access dispatches over the slot with a <c>switch</c> (Kernels/wgsl_ptr.slang). With the
/// slot read from the parameters, the shader compiler keeps one switch per load and cannot overlap the loads, so small kernels become
/// latency-bound (a 256 x 256 Q8_0 matvec took ~37 us on an RTX 4090). The host knows which slot each pointer argument addresses, so the
/// parameter words holding them (word 2j of pointer j: pointers come first, 8 bytes each) become literals, and the compiler folds the switches.</para>
/// <para>Read-only slots:  The emulated pointers (Kernels/wgsl_ptr.slang) bind every slot
/// as <c>var&lt;storage, read_write&gt; array&lt;atomic&lt;u32&gt;&gt;</c> and access it only through relaxed atomics, which the driver
/// cannot cache or combine. A slot the launch never writes (weights) can be <c>var&lt;storage, read&gt; array&lt;u32&gt;</c> instead: its
/// <c>atomicLoad(&amp;(s[i]))</c> become plain loads <c>s[i]</c>, and its stores and read-modify-writes (dead code for such a launch: the
/// slot <c>switch</c> still lists them) are removed. The bind group layout must then declare those bindings read-only.</para>
/// <para>Both work on the WGSL Slang emits for the prelude (one declaration per slot, every access <c>atomicXxx(&amp;(sl_wgK_N[index]), ...)</c>).
/// A slot with any other use (a compare-exchange, the variable passed elsewhere) stays read-write, so a kernel of another shape only
/// loses the speed-up, never correctness. The caller must only ask for slots the launch does not write.</para>
/// </remarks>
internal static partial class WgslSlotSpecialization
{
    /// <summary>Rewrites the slots of <paramref name="mask"/> (bit k = slot k, binding 1 + k) to read-only storage where the WGSL allows it.</summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="mask">The slots to make read-only.</param>
    /// <param name="applied">The slots that were made read-only (a subset of <paramref name="mask"/>).</param>
    /// <returns>The rewritten WGSL (unchanged when <paramref name="applied"/> is 0).</returns>
    public static string Apply(string wgsl, uint mask, out uint applied)
    {
        applied = 0;
        if (mask == 0)
        {
            return wgsl;
        }

        foreach (Match declaration in SlotDeclaration().Matches(wgsl))
        {
            int slot = int.Parse(declaration.Groups["slot"].ValueSpan, System.Globalization.CultureInfo.InvariantCulture);
            if (slot >= 32 || (mask & (1u << slot)) == 0)
            {
                continue;
            }

            if (TryRewriteSlot(wgsl, declaration.Groups["name"].Value, out string rewritten))
            {
                wgsl = rewritten;
                applied |= 1u << slot;
            }
        }

        return wgsl;
    }

    /// <summary>
    /// Replaces the parameter reads of the slot words of the first <paramref name="slots"/>.Length pointer arguments (byte offset 8j of
    /// the parameter buffer at binding 0) with the literal slot.
    /// </summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="slots">The slot of each pointer argument, in argument order.</param>
    /// <returns>The rewritten WGSL.</returns>
    public static string ConstantSlots(string wgsl, ReadOnlySpan<int> slots)
    {
        if (slots.IsEmpty)
        {
            return wgsl;
        }

        int[] bySlotWord = slots.ToArray();
        return ParameterWord().Replace(wgsl, match =>
        {
            int offset = int.Parse(match.Groups["offset"].ValueSpan, System.Globalization.CultureInfo.InvariantCulture);
            int pointer = offset / 8;
            return offset % 8 == 0 && pointer < bySlotWord.Length
                ? string.Create(System.Globalization.CultureInfo.InvariantCulture, $"u32({bySlotWord[pointer]})")
                : match.Value;
        });
    }

    /// <summary>
    /// Removes the slots from <paramref name="bufferCount"/> on (#2188): their <c>case u32(K)</c> blocks in the slot switches and their
    /// declarations. A launch's pointers only address the slots the host assigned (0 to its buffer count - 1), so those cases are dead,
    /// and without their declarations the pipeline layout and the bind groups need only 1 + <paramref name="bufferCount"/> bindings
    /// instead of 1 + all slots, each of which wgpu validates and tracks per dispatch (unused ones were bound to dummy buffers).
    /// </summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="bufferCount">The number of buffers the launch binds (slots 0 to <paramref name="bufferCount"/> - 1).</param>
    /// <param name="applied">True when the result declares no slot from <paramref name="bufferCount"/> on (its layout needs bindings 0
    /// to <paramref name="bufferCount"/> only); false leaves the kernel as it was (another shape, or no slot to remove).</param>
    /// <returns>The rewritten WGSL, or <paramref name="wgsl"/>.</returns>
    public static string DropUnusedSlots(string wgsl, int bufferCount, out bool applied)
    {
        applied = false;
        var declarations = SlotDeclaration().Matches(wgsl);
        if (declarations.Count == 0 || bufferCount >= declarations.Max(d => SlotOf(d.Groups["name"].Value)) + 1)
        {
            return wgsl;
        }

        var unused = declarations.Where(d => SlotOf(d.Groups["name"].Value) >= bufferCount)
            .Select(d => d.Groups["name"].Value).ToHashSet(StringComparer.Ordinal);
        var cut = new List<(int Start, int End)>();
        foreach (Match declaration in declarations)
        {
            if (unused.Contains(declaration.Groups["name"].Value))
            {
                cut.Add((declaration.Index, declaration.Index + declaration.Length));
            }
        }

        foreach (Match label in CaseLabel().Matches(wgsl))
        {
            int slot = int.Parse(label.Groups["slot"].ValueSpan, System.Globalization.CultureInfo.InvariantCulture);
            if (slot < bufferCount)
            {
                continue;
            }

            int open = SkipSpace(wgsl, label.Index + label.Length);
            int close = open < wgsl.Length && wgsl[open] == '{' ? ClosingBrace(wgsl, open) : -1;
            if (close < 0)
            {
                return wgsl;
            }

            // Only the case of a slot switch: its block uses that slot's variable and no other slot's.
            string body = wgsl[open..close];
            var used = SlotUse().Matches(body).Select(m => m.Value).Distinct(StringComparer.Ordinal).ToList();
            if (used.Count != 1 || !unused.Contains(used[0]) || SlotOf(used[0]) != slot)
            {
                return wgsl;
            }

            cut.Add((label.Index, close + 1));
        }

        var sb = new StringBuilder(wgsl.Length);
        int copied = 0;
        foreach (var (start, end) in cut.OrderBy(c => c.Start))
        {
            if (start < copied)
            {
                return wgsl;
            }

            sb.Append(wgsl, copied, start - copied);
            copied = end;
        }

        sb.Append(wgsl, copied, wgsl.Length - copied);
        string result = sb.ToString();
        foreach (string name in unused)
        {
            if (Regex.IsMatch(result, @"\b" + Regex.Escape(name) + @"\b"))
            {
                return wgsl;
            }
        }

        applied = true;
        return result;
    }

    /// <summary>
    /// Makes every read-write slot a plain <c>array&lt;u32&gt;</c> when the kernel only loads and stores whole words through its
    /// pointers (no narrow stores, which read-modify-write their word with <c>atomicAnd</c> / <c>atomicOr</c>, and no <c>Interlocked</c>
    /// operations): <c>atomicLoad(&amp;(s[i]))</c> becomes <c>s[i]</c> and <c>atomicStore(&amp;(s[i]), v);</c> becomes <c>s[i] = v;</c>.
    /// Relaxed atomic loads bypass the GPU's first-level cache, which made inputs every workgroup reads (a matvec's activation vector)
    /// an L2 round trip per word (#2132). Independent of the launch: the bind group layout stays read-write.
    /// </summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="applied">True when the kernel was rewritten.</param>
    /// <returns>The rewritten WGSL, or <paramref name="wgsl"/> when the kernel needs atomic access.</returns>
    public static string PlainAccess(string wgsl, out bool applied)
    {
        applied = false;
        var slots = SlotDeclaration().Matches(wgsl).Select(m => m.Groups["name"].Value).ToList();
        if (slots.Count == 0)
        {
            return wgsl;
        }

        var access = new Regex(@"\batomic(?<op>[A-Za-z]+)\s*\(\s*&\s*\(\s*(?<name>" + string.Join('|', slots.Select(Regex.Escape)) + @")\s*\[");
        var calls = access.Matches(wgsl);
        if (calls.Any(c => c.Groups["op"].Value is not ("Load" or "Store")))
        {
            return wgsl;
        }

        var sb = new StringBuilder(wgsl.Length);
        int copied = 0;
        foreach (Match declaration in SlotDeclaration().Matches(wgsl))
        {
            int type = wgsl.IndexOf("array<atomic<u32>>", declaration.Index, StringComparison.Ordinal);
            sb.Append(wgsl, copied, type - copied).Append("array<u32>");
            copied = type + "array<atomic<u32>>".Length;
        }

        foreach (Match call in calls)
        {
            int open = wgsl.IndexOf('(', call.Index);
            int close = Closing(wgsl, open);
            int indexOpen = call.Index + call.Length - 1;
            int indexClose = Closing(wgsl, indexOpen);
            if (close < 0 || indexClose < 0 || call.Index < copied)
            {
                return wgsl;
            }

            string target = call.Groups["name"].Value + wgsl[indexOpen..(indexClose + 1)];
            sb.Append(wgsl, copied, call.Index - copied);
            if (call.Groups["op"].Value == "Load")
            {
                sb.Append(target);
            }
            else
            {
                // atomicStore(&(s[i]), v) as a statement: the value is everything after the pointer argument's closing parenthesis and comma.
                int pointerClose = Closing(wgsl, wgsl.IndexOf('(', open + 1));
                int comma = SkipSpace(wgsl, pointerClose + 1);
                int end = SkipSpace(wgsl, close + 1);
                if (pointerClose < 0 || wgsl[comma] != ',' || end >= wgsl.Length || wgsl[end] != ';' || !StartsStatement(sb))
                {
                    return wgsl;
                }

                sb.Append(target).Append(" =").Append(wgsl, comma + 1, close - comma - 1);
            }

            copied = close + 1;
        }

        sb.Append(wgsl, copied, wgsl.Length - copied);
        string result = sb.ToString();
        foreach (string slot in slots)
        {
            // Any use left that is not an index (the array passed to a function, arrayLength) keeps the kernel atomic.
            foreach (Match use in new Regex(@"\b" + Regex.Escape(slot) + @"\b").Matches(result))
            {
                int after = SkipSpace(result, use.Index + use.Length);
                bool indexed = after < result.Length && result[after] == '[';
                bool declared = result.AsSpan(0, use.Index).TrimEnd().EndsWith(">", StringComparison.Ordinal)
                    && result.AsSpan(after).StartsWith(":", StringComparison.Ordinal);
                if (!indexed && !declared)
                {
                    return wgsl;
                }
            }
        }

        applied = true;
        return result;
    }

    private static bool TryRewriteSlot(string wgsl, string name, out string rewritten)
    {
        rewritten = wgsl;
        string declared = $"var<storage, read_write> {name} : array<atomic<u32>>;";
        int declaration = wgsl.IndexOf(declared, StringComparison.Ordinal);
        if (declaration < 0)
        {
            return false;
        }

        var sb = new StringBuilder(wgsl.Length);
        sb.Append(wgsl, 0, declaration).Append("var<storage, read> ").Append(name).Append(" : array<u32>;");
        int copied = declaration + declared.Length;
        var access = new Regex(@"\batomic(?<op>[A-Za-z]+)\s*\(\s*&\s*\(\s*" + Regex.Escape(name) + @"\s*\[");
        foreach (Match call in access.Matches(wgsl, copied))
        {
            int open = wgsl.IndexOf('(', call.Index);
            int close = Closing(wgsl, open);
            int indexOpen = call.Index + call.Length - 1;
            int indexClose = Closing(wgsl, indexOpen);
            if (close < 0 || indexClose < 0)
            {
                return false;
            }

            string op = call.Groups["op"].Value;
            string index = wgsl[(indexOpen + 1)..indexClose];
            sb.Append(wgsl, copied, call.Index - copied);
            copied = close + 1;
            switch (op)
            {
                case "Load":
                    sb.Append(name).Append('[').Append(index).Append(']');
                    break;
                case "Store" or "And" or "Or" or "Xor" or "Add" or "Sub" or "Max" or "Min" or "Exchange":
                    // A write the launch never executes. A statement of its own goes away; as a value (the old word) it reads 0.
                    int end = SkipSpace(wgsl, close + 1);
                    if (end < wgsl.Length && wgsl[end] == ';' && StartsStatement(sb))
                    {
                        copied = end + 1;
                    }
                    else if (op == "Store")
                    {
                        return false;
                    }
                    else
                    {
                        sb.Append("u32(0)");
                    }

                    break;
                default:
                    return false;
            }
        }

        sb.Append(wgsl, copied, wgsl.Length - copied);
        string result = sb.ToString();

        // Every remaining use must be a plain indexed load (or arrayLength); anything else keeps the slot read-write.
        foreach (Match use in new Regex(@"\b" + Regex.Escape(name) + @"\b").Matches(result))
        {
            int after = SkipSpace(result, use.Index + use.Length);
            bool indexed = after < result.Length && result[after] == '[';
            bool declaredHere = result.AsSpan(0, use.Index).EndsWith("var<storage, read> ", StringComparison.Ordinal);
            bool length = result.AsSpan(0, use.Index).TrimEnd().EndsWith("arrayLength(&", StringComparison.Ordinal);
            if (!indexed && !declaredHere && !length)
            {
                return false;
            }
        }

        rewritten = result;
        return true;
    }

    // The matching ')' or ']' of the bracket at `open`, or -1.
    private static int Closing(string text, int open)
    {
        int depth = 0;
        for (int i = open; i < text.Length; i++)
        {
            char c = text[i];
            if (c is '(' or '[')
            {
                depth++;
            }
            else if (c is ')' or ']')
            {
                depth--;
                if (depth == 0)
                {
                    return i;
                }
            }
        }

        return -1;
    }

    private static int SkipSpace(string text, int at)
    {
        while (at < text.Length && char.IsWhiteSpace(text[at]))
        {
            at++;
        }

        return at;
    }

    // True when the text written so far ends at a statement boundary (after '{', '}', ';' or a newline with only indentation).
    private static bool StartsStatement(StringBuilder sb)
    {
        for (int i = sb.Length - 1; i >= 0; i--)
        {
            char c = sb[i];
            if (c is ' ' or '\t' or '\r')
            {
                continue;
            }

            return c is '\n' or '{' or '}' or ';';
        }

        return true;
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

    // The slot of a slot variable name sl_wgK_N.
    private static int SlotOf(string name) =>
        int.Parse(name.AsSpan(5, name.IndexOf('_', 5) - 5), System.Globalization.CultureInfo.InvariantCulture);

    [GeneratedRegex(@"\bcase\s+u32\(\s*(?<slot>\d+)\s*\)\s*:")]
    private static partial Regex CaseLabel();

    [GeneratedRegex(@"\bsl_wg\d+_\d+\b")]
    private static partial Regex SlotUse();

    [GeneratedRegex(@"\bsl_params_[A-Za-z0-9_]*\[\(u32\((?<offset>\d+)\)\)/4\]")]
    private static partial Regex ParameterWord();

    [GeneratedRegex(@"@binding\(\s*\d+\s*\)\s*@group\(\s*0\s*\)\s*var<storage,\s*read_write>\s*(?<name>sl_wg(?<slot>\d+)_\d+)\s*:\s*array<atomic<u32>>;")]
    private static partial Regex SlotDeclaration();
}
