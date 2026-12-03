using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The LayerNorm forms that write split-f16 activation rows (#69: rows.slang <c>layernorm_wg</c> / <c>layernorm_cs</c> with
/// <c>LN_SPLIT</c> 1 or 2, both part counts, the channel-strided form with the row in registers and walked twice) and
/// <c>split_rows_narrow</c> compile to SPIR-V and CUDA C++ without a device, so a host without a working Vulkan driver still checks
/// the SPIR-V side.
/// </summary>
public sealed class NormSplitCopyKernelCodeTests
{
    [Fact]
    public void KernelsCompileToSpirVAndCuda()
    {
        var compiler = new SlangCompiler();
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            foreach (string split in new[] { "0", "1", "2" })
            {
                foreach (string parts in new[] { "1", "3" })
                {
                    var wg = Macros(768, split, parts);
                    Assert.True(compiler.CompileLibrary("rows.slang", "layernorm_wg", target, wg, null, TestContext.Current.CancellationToken).Code.Length > 0, $"layernorm_wg {split} {parts} {target}");
                    Assert.True(compiler.CompileLibrary("rows.slang", "layernorm", target, Macros(768, "0", parts), null, TestContext.Current.CancellationToken).Code.Length > 0, $"layernorm {target}");
                    foreach (int d in new[] { 96, 512 })
                    {
                        var cs = Macros(d, split, parts);
                        cs["SI"] = "49";
                        Assert.True(compiler.CompileLibrary("rows.slang", "layernorm_cs", target, cs, null, TestContext.Current.CancellationToken).Code.Length > 0, $"layernorm_cs D={d} {split} {parts} {target}");
                    }
                }
            }

            foreach (string lanes in new[] { "16", "32" })
            {
                var m = new Dictionary<string, string> { ["K"] = "384", ["X_STRIDE"] = "384", ["SPLIT_LANES"] = lanes };
                Assert.True(compiler.CompileLibrary("data.slang", "split_rows_narrow", target, m, null, TestContext.Current.CancellationToken).Code.Length > 0, $"split_rows_narrow {lanes} {target}");
            }
        }
    }

    private static Dictionary<string, string> Macros(int d, string split, string parts) => new()
    {
        ["SG"] = "32", ["D"] = $"{d}", ["R1"] = "1", ["S0"] = $"{d}", ["S1"] = "1", ["EPS"] = "1e-6", ["HAS_W"] = "1", ["HAS_B"] = "1",
        ["LN_YS"] = "1", ["LN_SPLIT"] = split, ["SPLIT_PARTS"] = parts,
    };
}
