using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// #827: Slang's Metal emitter folds a local used once into its use, also past a barrier, unless the kernel is compiled with debug
/// information (<c>SHARPLIGHT_MTL_SLANG_KEEP_LOCALS</c>, on by default). rows_split's workgroup sum reads its result into a local before
/// the barrier that lets other threads start the next reduction (<c>float r = sRed[0]; GroupMemoryBarrierWithGroupSync(); return r;</c>);
/// folded, the read moved after that barrier and the GroupNorm statistics of CogVideoX's VAE came out wrong in some runs. Checked on the
/// Metal code without a device.
/// </summary>
public sealed class MetalBarrierOrderCodeTests
{
    [Fact]
    public void WorkgroupSumReadsItsResultBeforeTheLastBarrier()
    {
        var macros = new Dictionary<string, string>
        {
            ["C"] = "8", ["S"] = "27648", ["G"] = "4", ["EPS"] = "1e-06", ["HAS_SCALE"] = "1", ["HAS_BIAS"] = "1", ["CHUNK"] = "4096",
        };
        var kernel = new SlangCompiler().CompileLibrary("rows_split.slang", "groupnorm_stats", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken);
        string source = Encoding.UTF8.GetString(kernel.Code);
        var function = Regex.Match(source, @"float wg_sum\w*\([^)]*\)\s*\{(?<body>.*?)\n\}", RegexOptions.Singleline);
        Assert.True(function.Success, "no wg_sum function in the Metal code");
        var statements = function.Groups["body"].Value.Split('\n')
            .Select(l => l.Trim())
            .Where(l => l.Length > 0 && !l.StartsWith("#line", StringComparison.Ordinal))
            .ToList();
        int last = statements.FindLastIndex(l => l.StartsWith("threadgroup_barrier", StringComparison.Ordinal));
        Assert.True(last >= 0, "no barrier in wg_sum");
        string returned = statements[last + 1];
        // The statement after the last barrier returns a local, not a read of threadgroup memory.
        Assert.Matches(@"^return \w+;$", returned);
    }
}
