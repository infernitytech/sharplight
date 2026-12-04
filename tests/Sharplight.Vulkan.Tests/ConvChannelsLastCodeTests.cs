using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// conv_cl.slang compiles to SPIR-V and CUDA C++ without a device in the forms the lowering writes, among them the scaled form of
/// fast matrix precision (<c>SCALED</c>: one to four 16-pixel blocks per subgroup, 32-value double-buffered and 64-value
/// single-buffered K steps), so a host without a working Vulkan driver still checks the SPIR-V side. The scaled output form a
/// producer writes for its scaled readers (<c>YS</c>, #542) is compiled in conv_cl's store (even and odd FRAG_N) and in
/// conv_splitk_reduce (16 or 8 channels per workgroup row, with and without the f32 output), and since #566 in conv_dw and pool.
/// </summary>
public sealed class ConvChannelsLastCodeTests
{
    [Theory]
    [InlineData(false, 1, 2, 4, 32)]
    [InlineData(false, 1, 2, 1, 32)]   // the plain form's small-grid tile (#906)
    [InlineData(false, 1, 2, 1, 64)]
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
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl", target, conv, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_cl {target}");
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl_stage", target, stage, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_cl_stage {target}");
        }
    }

    /// <summary>
    /// The scaled output forms (<c>YS</c>) of conv_cl, conv_splitk_reduce, conv_dw and pool compile for SPIR-V and CUDA C++; with
    /// <paramref name="concat"/> as a channel range of a 256-channel concatenation's scaled form (#567: <c>YS_PS</c> / <c>YS_EN</c>,
    /// and conv_cl reading its x as such a range, <c>XE_N</c>).
    /// </summary>
    [Theory]
    [InlineData(4, 96, false, false)]
    [InlineData(2, 96, true, false)]
    [InlineData(1, 24, false, false)]   // odd FRAG_N: the items go through the subgroup's slice of the A tiles
    [InlineData(2, 96, true, true)]
    [InlineData(1, 24, false, true)]
    public void ScaledOutputCompiles(int fragN, int o, bool only, bool concat)
    {
        var compiler = new SlangCompiler();
        var conv = new Dictionary<string, string>
        {
            ["C"] = "64", ["H"] = "20", ["W"] = "20", ["O"] = $"{o}", ["HO"] = "20", ["WO"] = "20", ["CG"] = "64", ["OG"] = $"{o}", ["G"] = "1",
            ["KH"] = "3", ["KW"] = "3", ["SH"] = "1", ["SW"] = "1", ["PH"] = "1", ["PW"] = "1", ["DH"] = "1", ["DW"] = "1",
            ["XS_N"] = "25600", ["XS_H"] = "1280", ["XS_W"] = "64", ["NOPAD"] = "0", ["XBF16"] = "0",
            ["WARPS_M"] = "1", ["WARPS_N"] = "2", ["FRAG_M"] = "4", ["FRAG_N"] = $"{fragN}", ["CL_SINGLE"] = "1",
            ["X_PARTS"] = "1", ["PART_C"] = "64", ["TBK"] = "64", ["SCALED"] = "1", ["HAS_BIAS"] = "1", ["SPLITK"] = "1",
            ["KPS"] = "576", ["YS"] = "1", ["YS_ONLY"] = only ? "1" : "0",
        };
        var reduce = new Dictionary<string, string>
        {
            ["SPLITK"] = "2", ["O"] = $"{o}", ["HW"] = "400", ["HAS_BIAS"] = "1", ["YS"] = "1", ["YS_ONLY"] = only ? "1" : "0",
        };
        var dw = new Dictionary<string, string>
        {
            ["C"] = $"{o}", ["H"] = "20", ["W"] = "20", ["O"] = $"{o}", ["HO"] = "20", ["WO"] = "20", ["CG"] = "1", ["OG"] = "1", ["G"] = $"{o}",
            ["KH"] = "3", ["KW"] = "3", ["SH"] = "1", ["SW"] = "1", ["PH"] = "1", ["PW"] = "1", ["DH"] = "1", ["DW"] = "1",
            ["XS_N"] = $"{o * 400}", ["XS_C"] = "400", ["XS_H"] = "20", ["XS_W"] = "1", ["WFMT"] = "0", ["ROW_BYTES"] = "36ull", ["HAS_BIAS"] = "1",
            ["NOPAD"] = "0", ["DW_V"] = "1", ["YS"] = "1", ["YS_ONLY"] = only ? "1" : "0",
        };
        var pool = new Dictionary<string, string>
        {
            ["C"] = $"{o}", ["H"] = "20", ["W"] = "20", ["HO"] = "10", ["WO"] = "10", ["KH"] = "3", ["KW"] = "3", ["SH"] = "2", ["SW"] = "2",
            ["PH"] = "1", ["PW"] = "1", ["PB"] = "1", ["PR"] = "1", ["DH"] = "1", ["DW"] = "1", ["XS_N"] = $"{o * 400}", ["XS_C"] = "400",
            ["XS_H"] = "20", ["XS_W"] = "1", ["MODE"] = only ? "0" : "1", ["COUNT_PAD"] = "0", ["YS"] = "1", ["YS_ONLY"] = only ? "1" : "0",
        };
        if (concat)
        {
            foreach (var (macros, pixels) in new[] { (conv, 400), (reduce, 400), (dw, 400), (pool, 100) })
            {
                macros["YS_PS"] = "32";
                macros["YS_EN"] = $"{32 * pixels}";
            }

            conv["XE_N"] = $"{32 * 400}";
            conv["XS_N"] = $"{256 * 400}";
            conv["XS_H"] = $"{256 * 20}";
            conv["XS_W"] = "256";
        }

        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl", target, conv, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_cl {target}");
            Assert.True(compiler.CompileLibrary("conv.slang", "conv_splitk_reduce", target, reduce, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_splitk_reduce {target}");
            Assert.True(compiler.CompileLibrary("conv.slang", "conv_dw", target, dw, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_dw {target}");
            Assert.True(compiler.CompileLibrary("spatial.slang", "pool", target, pool, null, TestContext.Current.CancellationToken).Code.Length > 0, $"pool {target}");
        }
    }
}
