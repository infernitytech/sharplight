using System.Globalization;
using System.Text.RegularExpressions;

namespace Sharplight.WebGpu;

/// <summary>
/// Moves a kernel's launch parameters from the storage buffer at binding 0 into immediate data (#2292; wgpu-native's <c>var&lt;immediate&gt;</c>,
/// push constants on Vulkan). The kernels read their parameter block as constant words (<c>sl_params_X[(u32(K))/4]</c>, and the
/// folded grid's <c>sl_params_X[Nu]</c>, <see cref="WgslGridFold"/>); these become <c>sl_imm.w[K/4]</c>. A kernel's first loads then
/// need neither the parameter buffer's descriptor nor a load from it before its addresses are known, which is what each dispatch's
/// latency behind WebGPU's barrier was made of.
/// </summary>
internal static partial class WgslImmediates
{
    /// <summary>The name of the immediate block in the rewritten WGSL.</summary>
    public const string BlockName = "sl_imm";

    /// <summary>Rewrites the parameter reads of <paramref name="wgsl"/> to immediate data.</summary>
    /// <param name="wgsl">The kernel's WGSL.</param>
    /// <param name="maxBytes">The device's immediate bytes.</param>
    /// <param name="rewritten">The rewritten WGSL (the input when false is returned).</param>
    /// <param name="bytes">The leading bytes of the parameter block the kernel reads (a multiple of 4), or 0 when false is returned.</param>
    /// <returns>False when the kernel has no parameter buffer, reads it other than by constant words, or reads past <paramref name="maxBytes"/>.</returns>
    public static bool TryApply(string wgsl, uint maxBytes, out string rewritten, out uint bytes)
    {
        rewritten = wgsl;
        bytes = 0;
        var declaration = Declaration().Match(wgsl);
        if (!declaration.Success)
        {
            return false;
        }

        string name = declaration.Groups["name"].Value;
        var word = new Regex(@"\b" + Regex.Escape(name) + @"\[(?:\(u32\((?<offset>\d+)\)\)/4|(?<word>\d+)u)\]", RegexOptions.CultureInvariant);
        int uses = new Regex(@"\b" + Regex.Escape(name) + @"\b", RegexOptions.CultureInvariant).Count(wgsl);
        var words = word.Matches(wgsl);
        if (words.Count != uses - 1)
        {
            return false;
        }

        int last = 0;
        foreach (Match m in words)
        {
            last = Math.Max(last, WordOf(m));
        }

        uint needed = 4 * (uint)(last + 1);
        if (needed > maxBytes)
        {
            return false;
        }

        string body = word.Replace(wgsl, m => string.Create(CultureInfo.InvariantCulture, $"{BlockName}.w[{WordOf(m)}]"));
        var redeclared = Declaration().Match(body);
        rewritten = string.Concat(body.AsSpan(0, redeclared.Index),
            string.Create(CultureInfo.InvariantCulture, $"struct SlImmediates {{ w : array<u32, {last + 1}>, }};\nvar<immediate> {BlockName} : SlImmediates;"),
            body.AsSpan(redeclared.Index + redeclared.Length));
        bytes = needed;
        return true;
    }

    private static int WordOf(Match m) => m.Groups["offset"].Success
        ? int.Parse(m.Groups["offset"].ValueSpan, CultureInfo.InvariantCulture) / 4
        : int.Parse(m.Groups["word"].ValueSpan, CultureInfo.InvariantCulture);

    [GeneratedRegex(@"@binding\(\s*0\s*\)\s*@group\(\s*0\s*\)\s*var<storage,\s*read>\s*(?<name>sl_params_[A-Za-z0-9_]*)\s*:\s*array<u32>;")]
    private static partial Regex Declaration();
}
