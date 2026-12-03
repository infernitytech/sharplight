using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// grid_sample (general.slang) compiles to SPIR-V and CUDA C++ without a device in its dense form and when it stores through the
/// output's strides (<c>YS_N</c> .. <c>YS_W</c>: RAFT's correlation lookups written into their 81-value runs of the 324-value rows of
/// the lookups' concatenation, #538), for every mode, so a host without a working Vulkan driver still checks the SPIR-V side.
/// </summary>
public sealed class GridSampleKernelCodeTests
{
    [Theory]
    [InlineData(0, false)]
    [InlineData(0, true)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    public void CompilesToSpirVAndCuda(int mode, bool strided)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32", ["C"] = "1", ["H"] = "65", ["W"] = "120", ["HO"] = "9", ["WO"] = "9", ["XS_N"] = "7800", ["XS_C"] = "7800", ["XS_H"] = "120",
            ["XS_W"] = "1", ["MODE"] = $"{mode}", ["PAD"] = "0", ["ALIGN"] = "1",
        };
        if (strided)
        {
            macros["YS_N"] = "324";
            macros["YS_C"] = "81";
            macros["YS_H"] = "9";
            macros["YS_W"] = "1";
        }

        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            Assert.True(compiler.CompileLibrary("general.slang", "grid_sample", target, macros, null, TestContext.Current.CancellationToken).Code.Length > 0, $"grid_sample {target}");
        }
    }
}
