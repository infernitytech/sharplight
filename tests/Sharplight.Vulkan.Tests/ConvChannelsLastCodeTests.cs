using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// conv_cl.slang compiles to SPIR-V and CUDA C++ without a device in the forms the lowering writes, among them the scaled form of
/// fast matrix precision (<c>SCALED</c>: one to four 16-pixel blocks per subgroup, 32-value double-buffered and 64-value
/// single-buffered K steps), so a host without a working Vulkan driver still checks the SPIR-V side.
/// </summary>
public sealed class ConvChannelsLastCodeTests
{
    [Theory]
    [InlineData(false, 1, 2, 4, 32)]
    [InlineData(true, 1, 2, 4, 32)]   // four blocks per subgroup
    [InlineData(true, 2, 2, 2, 32)]   // one block per subgroup
    [InlineData(true, 1, 2, 2, 64)]   // the Vulkan default K step (CL_SINGLE)
    [InlineData(true, 2, 2, 4, 64)]
    public void CompilesToSpirVAndCuda(bool scaled, int warpsM, int warpsN, int fragN, int tileK)
    {
        var compiler = new SlangCompiler();
        var conv = new Dictionary<string, string>
        {
            ["C"] = "64", ["H"] = "20", ["W"] = "20", ["O"] = "96", ["HO"] = "20", ["WO"] = "20", ["CG"] = "64", ["OG"] = "96", ["G"] = "1",
            ["KH"] = "3", ["KW"] = "3", ["SH"] = "1", ["SW"] = "1", ["PH"] = "1", ["PW"] = "1", ["DH"] = "1", ["DW"] = "1",
            ["XS_N"] = "25600", ["XS_H"] = "1280", ["XS_W"] = "64", ["NOPAD"] = "0", ["XBF16"] = "0",
            ["WARPS_M"] = $"{warpsM}", ["WARPS_N"] = $"{warpsN}", ["FRAG_M"] = "4", ["FRAG_N"] = $"{fragN}", ["CL_SINGLE"] = tileK == 64 ? "1" : "0",
            ["X_PARTS"] = "1", ["PART_C"] = "64", ["TBK"] = $"{tileK}", ["SCALED"] = scaled ? "1" : "0", ["HAS_BIAS"] = "1", ["SPLITK"] = "2",
            ["KPS"] = $"{288 / tileK * tileK}",
        };
        var stage = new Dictionary<string, string>
        {
            ["C"] = "64", ["H"] = "20", ["W"] = "20", ["XS_N"] = "25600", ["XS_C"] = "400", ["XS_H"] = "20", ["XS_W"] = "1", ["XFMT"] = "0",
            ["OS_N"] = "25600", ["OS_H"] = "1280", ["OS_W"] = "64", ["C_OFF"] = "0", ["V"] = "16", ["XBF16"] = "0", ["SCALED"] = scaled ? "1" : "0",
        };
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl", target, conv).Code.Length > 0, $"conv_cl {target}");
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl_stage", target, stage).Code.Length > 0, $"conv_cl_stage {target}");
        }
    }
}
