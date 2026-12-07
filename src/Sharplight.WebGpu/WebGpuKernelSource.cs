using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// The WGSL of a compiled kernel prepared for one implementation: the header lines Sharplight puts in front (<c>// sharplight-...</c>)
/// dropped, the <c>enable subgroups;</c> directive dropped where subgroups come from wgpu-native's own feature (its shader compiler
/// rejects the directive), and the compute entry point's name.
/// </summary>
internal sealed partial record WebGpuKernelSource(string Wgsl, string EntryPoint)
{
    /// <summary>Prepares <paramref name="code"/>.</summary>
    /// <param name="code">The kernel's code as compiled.</param>
    /// <param name="standardSubgroups">True when the device has WebGPU's standard <c>subgroups</c> feature.</param>
    /// <exception cref="InvalidOperationException">The code has no compute entry point.</exception>
    public static WebGpuKernelSource Parse(string code, bool standardSubgroups)
    {
        var lines = code.Split('\n').Where(l => !l.StartsWith("// sharplight-", StringComparison.Ordinal));
        if (!standardSubgroups)
        {
            lines = lines.Where(l => l.Trim() != "enable subgroups;");
        }

        string wgsl = string.Join('\n', lines);
        var entry = EntryPointName().Match(wgsl);
        return entry.Success
            ? new WebGpuKernelSource(wgsl, entry.Groups["name"].Value)
            : throw new InvalidOperationException("The kernel's WGSL has no @compute entry point.");
    }

    [GeneratedRegex(@"@compute\s*(?:@workgroup_size\([^)]*\)\s*)?fn\s+(?<name>[A-Za-z_][A-Za-z_0-9]*)")]
    private static partial Regex EntryPointName();
}
