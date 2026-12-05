using System.Text;
using Sharplight.Shaders;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The workgroup reductions of the CUDA row kernels (#1711): the lane count is the constant 32, not <c>warpSize</c> (which NVVM does not
/// fold, so <c>256 / lanes</c> became an integer division and the loop over the per-warp partials a runtime-bounded one), and the float
/// subgroup sums / maxima are the unrolled full-warp shuffles of <c>common.slang</c>'s prelude (layernorm_wg at 1,576 x 768 rows on the
/// RTX 4090 took 7.2 µs against 5.1 µs for the same source on Vulkan; the fused LayerNorm + QDQ codes kernel 10.2 vs 5.1).
/// </summary>
public sealed class RowReductionCodeTests
{
    [Fact]
    public void LayerNormWorkgroupReductionUsesConstantLanesAndUnrolledShuffles()
    {
        var macros = new Dictionary<string, string>
        {
            ["D"] = "768", ["R1"] = "1", ["S0"] = "768", ["S1"] = "768", ["EPS"] = "1e-12", ["HAS_W"] = "1", ["HAS_B"] = "1", ["SG"] = "32",
        };

        string source = Encoding.UTF8.GetString(
            new SlangCompiler().CompileLibrary("rows.slang", "layernorm_wg", ShaderTarget.CudaSource, macros, null, TestContext.Current.CancellationToken).Code);

        Assert.DoesNotContain("warpSize", source);
        Assert.Contains("sl_wave_sum_f(", source);
        Assert.Contains("sl_wave_first()", source);
    }
}
