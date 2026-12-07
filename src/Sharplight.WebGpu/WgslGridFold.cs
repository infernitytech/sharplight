using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// Grids above WebGPU's workgroups per dimension (65,535 by default; #2132): the launch's X workgroups are dispatched as
/// <c>pieces</c> runs of <c>width</c> workgroups stacked along Y, and the kernel's entry point rebuilds its workgroup id from that:
/// <c>x = wg.x + (wg.y % pieces) * width</c>, <c>y = wg.y / pieces</c>; workgroups past the launch's X leave at once (a workgroup-uniform
/// return, so barriers stay in uniform control flow). The true X, the width and the pieces are the last three words of the launch's
/// parameter block (<see cref="FirstWord"/>), so one pipeline serves every folded grid of the kernel.
/// </summary>
internal static partial class WgslGridFold
{
    /// <summary>Byte offset of the three fold words (X, width, pieces) in a launch's parameter block; arguments must end before it.</summary>
    public const int FirstWord = ParameterBlock - 12;

    /// <summary>Bytes of a launch's parameter block (the provider's parameter stride).</summary>
    public const int ParameterBlock = 256;

    /// <summary>The dispatch of a grid of <paramref name="x"/> workgroups along X within <paramref name="max"/> per dimension.</summary>
    /// <param name="x">The launch's workgroups along X.</param>
    /// <param name="max">The device's workgroups per dimension.</param>
    /// <returns>The workgroups dispatched along X and how many such pieces stack along Y.</returns>
    public static (uint Width, uint Pieces) Split(uint x, uint max)
    {
        uint pieces = (uint)((x + (ulong)max - 1) / max);
        uint width = (uint)((x + (ulong)pieces - 1) / pieces);
        return (width, pieces);
    }

    /// <summary>Rewrites the compute entry point of <paramref name="wgsl"/> for folded grids.</summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="folded">The rewritten WGSL.</param>
    /// <returns>False when the entry point has a shape the rewrite does not know (no parameter buffer, other builtins).</returns>
    public static bool TryApply(string wgsl, out string folded)
    {
        folded = wgsl;
        var parameters = ParameterBuffer().Match(wgsl);
        var entry = EntryPoint().Match(wgsl);
        if (!parameters.Success || !entry.Success)
        {
            return false;
        }

        int open = entry.Index + entry.Length - 1;
        int close = Closing(wgsl, open);
        int body = close < 0 ? -1 : wgsl.IndexOf('{', close);
        if (body < 0)
        {
            return false;
        }

        string size = entry.Groups["size"].Success ? entry.Groups["size"].Value : "1, 1, 1";
        string? group = null, local = null, global = null;
        var kept = new List<string>();
        foreach (string parameter in SplitTopLevel(wgsl[(open + 1)..close]))
        {
            var builtin = Builtin().Match(parameter);
            if (!builtin.Success)
            {
                if (parameter.Trim().Length > 0)
                {
                    return false;
                }

                continue;
            }

            switch (builtin.Groups["kind"].Value)
            {
                case "workgroup_id":
                    group = builtin.Groups["name"].Value;
                    break;
                case "global_invocation_id":
                    global = builtin.Groups["name"].Value;
                    break;
                case "local_invocation_id":
                    local = builtin.Groups["name"].Value;
                    kept.Add(parameter.Trim());
                    break;
                case "num_workgroups":
                    return false;
                default:
                    kept.Add(parameter.Trim());
                    break;
            }
        }

        if (global is not null && local is null)
        {
            local = "sl_fold_lid";
            kept.Add("@builtin(local_invocation_id) sl_fold_lid : vec3<u32>");
        }

        kept.Insert(0, "@builtin(workgroup_id) sl_fold_wg : vec3<u32>");
        group ??= "sl_fold_gid";
        string p = parameters.Groups["name"].Value;
        int word = FirstWord / 4;
        var prologue = new StringBuilder();
        prologue.Append(CultureInfo.InvariantCulture, $"\n    let sl_fold_x : u32 = {p}[{word}u];");
        prologue.Append(CultureInfo.InvariantCulture, $"\n    let sl_fold_w : u32 = {p}[{word + 1}u];");
        prologue.Append(CultureInfo.InvariantCulture, $"\n    let sl_fold_n : u32 = {p}[{word + 2}u];");
        prologue.Append(CultureInfo.InvariantCulture,
            $"\n    let {group} : vec3<u32> = vec3<u32>(sl_fold_wg.x + (sl_fold_wg.y % sl_fold_n) * sl_fold_w, sl_fold_wg.y / sl_fold_n, sl_fold_wg.z);");
        prologue.Append(CultureInfo.InvariantCulture, $"\n    if ({group}.x >= sl_fold_x) {{ return; }}");
        if (global is not null)
        {
            prologue.Append(CultureInfo.InvariantCulture, $"\n    let {global} : vec3<u32> = {group} * vec3<u32>({size}) + {local};");
        }

        folded = new StringBuilder(wgsl.Length + prologue.Length + 128)
            .Append(wgsl, 0, open + 1).Append(string.Join(", ", kept)).Append(wgsl, close, body + 1 - close).Append(prologue)
            .Append(wgsl, body + 1, wgsl.Length - body - 1).ToString();
        return true;
    }

    private static List<string> SplitTopLevel(string text)
    {
        var parts = new List<string>();
        int depth = 0, start = 0;
        for (int i = 0; i < text.Length; i++)
        {
            switch (text[i])
            {
                case '(' or '<':
                    depth++;
                    break;
                case ')' or '>':
                    depth--;
                    break;
                case ',' when depth == 0:
                    parts.Add(text[start..i]);
                    start = i + 1;
                    break;
            }
        }

        parts.Add(text[start..]);
        return parts;
    }

    private static int Closing(string text, int open)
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

    [GeneratedRegex(@"var<storage,\s*read>\s*(?<name>sl_params_[A-Za-z0-9_]*)\s*:\s*array<u32>;")]
    private static partial Regex ParameterBuffer();

    [GeneratedRegex(@"@compute\s*(?:@workgroup_size\((?<size>[^)]*)\)\s*)?fn\s+[A-Za-z_][A-Za-z_0-9]*\s*\(")]
    private static partial Regex EntryPoint();

    [GeneratedRegex(@"^\s*@builtin\((?<kind>[a-z_]+)\)\s*(?<name>[A-Za-z_][A-Za-z_0-9]*)\s*:")]
    private static partial Regex Builtin();
}
