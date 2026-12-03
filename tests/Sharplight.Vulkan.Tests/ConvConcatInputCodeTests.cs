using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// conv_cm.slang compiles to SPIR-V and CUDA C++ without a device when it reads a channel concatenation from its two parts
/// (<c>X2_C0</c>, #465): the split f16 form with 8-channel tap-major items, its per-value form (channels no multiple of 8) and the
/// bf16 form (channel-major K), so a host without a working Vulkan driver still checks the SPIR-V side.
/// </summary>
public sealed class ConvConcatInputCodeTests
{
    [Theory]
    [InlineData(4, 384, 1, 5)]   // RAFT's ConvGRU: tap-major 8-channel items
    [InlineData(4, 130, 3, 3)]   // tap-major, stepped channel by channel
    [InlineData(3, 384, 1, 5)]   // bf16 x 6, channel-major K
    public void CompilesToSpirVAndCuda(int parts, int channels, int kh, int kw)
    {
        var compiler = new SlangCompiler();
        int k = channels * kh * kw;
        var macros = new Dictionary<string, string>
        {
            ["C"] = $"{channels}", ["H"] = "65", ["W"] = "120", ["O"] = "128", ["HO"] = "65", ["WO"] = "120", ["CG"] = $"{channels}", ["OG"] = "128",
            ["G"] = "1", ["KH"] = $"{kh}", ["KW"] = $"{kw}", ["SH"] = "1", ["SW"] = "1", ["PH"] = $"{kh / 2}", ["PW"] = $"{kw / 2}", ["DH"] = "1", ["DW"] = "1",
            ["XS_N"] = "998400", ["XS_C"] = "7800", ["XS_H"] = "120", ["XS_W"] = "1", ["WFMT"] = "0", ["ROW_BYTES"] = $"{4 * k}ull",
            ["NOPAD"] = "0", ["PARTS"] = $"{parts}", ["CONV_FRAG8"] = "0", ["HI_ONLY"] = "0", ["FRAG_N"] = parts == 4 ? "2" : "1", ["TBK"] = "32",
            ["WARPS_M"] = "2", ["A_VEC"] = k % 8 == 0 ? "1" : "0", ["TAP_MAJOR"] = parts == 4 ? "1" : "0", ["HAS_BIAS"] = "0", ["SPLITK"] = "2",
            ["KPS"] = $"{(k / 32 + 1) / 2 * 32}",
            ["X2_C0"] = "128", ["X2S_N"] = "2496000", ["X2S_C"] = "7800", ["X2S_H"] = "120", ["X2S_W"] = "1",
        };
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            Assert.True(compiler.CompileLibrary("conv_cm.slang", "conv_cm", target, macros, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_cm {target}");
        }
    }

    /// <summary>
    /// conv_cl_stage of one part of a concatenation into its channel range (#537): plain f16 / bf16 and the scaled form, whose
    /// exponent planes take the whole tensor's channel count (<c>CT</c>) and the part's offset.
    /// </summary>
    [Theory]
    [InlineData(0, 0)]
    [InlineData(1, 0)]
    [InlineData(0, 1)]
    public void StagesAPartToSpirVAndCuda(int scaled, int bf16)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32", ["C"] = "128", ["H"] = "55", ["W"] = "128", ["XS_N"] = "901120", ["XS_C"] = "7040", ["XS_H"] = "128", ["XS_W"] = "1", ["XFMT"] = "0",
            ["OS_N"] = "2703360", ["OS_H"] = "49152", ["OS_W"] = "384", ["C_OFF"] = "256", ["V"] = "16", ["XBF16"] = $"{bf16}", ["SCALED"] = $"{scaled}",
            ["CT"] = "384",
        };
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            Assert.True(compiler.CompileLibrary("conv_cl.slang", "conv_cl_stage", target, macros, null, TestContext.Current.CancellationToken).Code.Length > 0, $"conv_cl_stage {target}");
        }
    }
}
