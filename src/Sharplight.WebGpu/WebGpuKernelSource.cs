using System.Text;
using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// The WGSL of a compiled kernel prepared for one implementation: the header lines Sharplight puts in front (<c>// sharplight-...</c>)
/// dropped, the <c>enable subgroups;</c> directive dropped where subgroups come from wgpu-native's own feature (its shader compiler
/// rejects the directive), the lane argument of <c>subgroupShuffle*</c> calls made <c>u32</c> (Slang passes an <c>i32</c>, which WGSL allows
/// but naga rejects), and the compute entry point's name. With WebGPU's standard <c>subgroups</c> feature (Dawn, emdawnwebgpu in the
/// browser, #2130) a <c>diagnostic(off, subgroup_uniformity);</c> directive follows the <c>enable</c> lines: Tint rejects subgroup
/// operations under control flow it cannot prove subgroup-uniform (row guards on the invocation id), which the kernels use on purpose
/// (every lane of a subgroup takes the same branch, as on Vulkan / CUDA / Metal).
/// </summary>
internal sealed partial record WebGpuKernelSource(string Wgsl, string EntryPoint)
{
    /// <summary>Prepares <paramref name="code"/>.</summary>
    /// <param name="code">The kernel's code as compiled.</param>
    /// <param name="standardSubgroups">True when the device has WebGPU's standard <c>subgroups</c> feature.</param>
    /// <param name="disableUniformityAnalysis">True to add Chromium's <c>chromium_disable_uniformity_analysis</c> extension
    /// (<see cref="WebGpuProviderOptions.DisableUniformityAnalysis"/>).</param>
    /// <exception cref="InvalidOperationException">The code has no compute entry point.</exception>
    public static WebGpuKernelSource Parse(string code, bool standardSubgroups, bool disableUniformityAnalysis = false)
    {
        var lines = code.Split('\n').Where(l => !l.StartsWith("// sharplight-", StringComparison.Ordinal));
        if (!standardSubgroups)
        {
            lines = lines.Where(l => l.Trim() != "enable subgroups;");
        }

        if (standardSubgroups && code.Contains("enable subgroups;", StringComparison.Ordinal))
        {
            // Kernels compiled without subgroup operations (one-lane subgroups, #2131) have no enable line and need no diagnostic.
            lines = WithDirectiveAfterEnables(lines.ToList(), "diagnostic(off, subgroup_uniformity);");
        }

        if (disableUniformityAnalysis)
        {
            lines = WithDirectiveAfterEnables(lines.ToList(), "enable chromium_disable_uniformity_analysis;");
        }

        string wgsl = UnsignedShuffleLanes(string.Join('\n', lines));
        var entry = EntryPointName().Match(wgsl);
        return entry.Success
            ? new WebGpuKernelSource(wgsl, entry.Groups["name"].Value)
            : throw new InvalidOperationException("The kernel's WGSL has no @compute entry point.");
    }

    /// <summary>Inserts <paramref name="directive"/> after the last leading <c>enable</c> / <c>requires</c> / <c>diagnostic</c> line (directives precede declarations).</summary>
    private static List<string> WithDirectiveAfterEnables(List<string> lines, string directive)
    {
        int at = 0;
        for (int i = 0; i < lines.Count; i++)
        {
            string line = lines[i].Trim();
            if (line.StartsWith("enable ", StringComparison.Ordinal) || line.StartsWith("requires ", StringComparison.Ordinal)
                || line.StartsWith("diagnostic", StringComparison.Ordinal))
            {
                at = i + 1;
            }
            else if (line.Length > 0 && !line.StartsWith("//", StringComparison.Ordinal))
            {
                break;
            }
        }

        lines.Insert(at, directive);
        return lines;
    }

    /// <summary>Wraps the second argument of every <c>subgroupShuffle</c>, <c>subgroupShuffleXor</c>, <c>-Up</c> and <c>-Down</c> call in <c>u32(...)</c>.</summary>
    internal static string UnsignedShuffleLanes(string wgsl)
    {
        var sb = new StringBuilder(wgsl.Length + 64);
        int copied = 0;
        foreach (Match call in ShuffleCall().Matches(wgsl))
        {
            int open = call.Index + call.Length - 1;
            int comma = -1, close = -1, depth = 0;
            for (int i = open; i < wgsl.Length && close < 0; i++)
            {
                switch (wgsl[i])
                {
                    case '(':
                        depth++;
                        break;
                    case ')':
                        depth--;
                        if (depth == 0)
                        {
                            close = i;
                        }

                        break;
                    case ',' when depth == 1 && comma < 0:
                        comma = i;
                        break;
                }
            }

            if (comma < 0 || close < 0 || comma < copied)
            {
                continue;
            }

            sb.Append(wgsl, copied, comma + 1 - copied).Append(" u32(").Append(wgsl, comma + 1, close - comma - 1).Append(')');
            copied = close;
        }

        return sb.Append(wgsl, copied, wgsl.Length - copied).ToString();
    }

    [GeneratedRegex(@"\bsubgroupShuffle(?:Xor|Up|Down)?\s*\(")]
    private static partial Regex ShuffleCall();

    [GeneratedRegex(@"@compute\s*(?:@workgroup_size\([^)]*\)\s*)?fn\s+(?<name>[A-Za-z_][A-Za-z_0-9]*)")]
    private static partial Regex EntryPointName();
}
