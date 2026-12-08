namespace Sharplight.WebGpu.Tests;

/// <summary>
/// The pass that moves a kernel's parameter block into immediate data (#2292, <see cref="WgslImmediates"/>), on WGSL shaped like Slang's output
/// after the launch passes. Whether the result compiles and runs is checked by <c>WebGpuLlmTests</c> and the kernel suite on the WebGPU provider.
/// </summary>
public sealed class WgslImmediatesTests
{
    private const string Kernel = """
        @binding(0) @group(0) var<storage, read> sl_params_Params_0_0 : array<u32>;
        @binding(1) @group(0) var<storage, read_write> sl_wg0_0 : array<u32>;
        @compute
        @workgroup_size(64, 1, 1)
        fn main(@builtin(workgroup_id) gid_0 : vec3<u32>)
        {
            var _S5 : u32 = sl_params_Params_0_0[(u32(4))/4];
            var _S6 : u32 = sl_params_Params_0_0[(u32(12))/4];
            sl_wg0_0[_S5 + gid_0.x] = _S6;
        }
        """;

    [Fact]
    public void ParameterWordsBecomeImmediates()
    {
        Assert.True(WgslImmediates.TryApply(Kernel, 256, out string wgsl, out uint bytes));

        Assert.Equal(16u, bytes);
        Assert.DoesNotContain("sl_params_", wgsl, StringComparison.Ordinal);
        Assert.DoesNotContain("@binding(0)", wgsl, StringComparison.Ordinal);
        Assert.Contains("struct SlImmediates { w : array<u32, 4>, };\nvar<immediate> sl_imm : SlImmediates;", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S5 : u32 = sl_imm.w[1];", wgsl, StringComparison.Ordinal);
        Assert.Contains("var _S6 : u32 = sl_imm.w[3];", wgsl, StringComparison.Ordinal);
        Assert.Contains("@binding(1) @group(0) var<storage, read_write> sl_wg0_0", wgsl, StringComparison.Ordinal);
    }

    // A folded grid reads its words at the end of the block (WgslGridFold.FirstWord): the whole 256-byte block is immediate data.
    [Fact]
    public void FoldedGridWordsAreImmediatesToo()
    {
        Assert.True(WgslGridFold.TryApply(Kernel, out string folded));
        Assert.True(WgslImmediates.TryApply(folded, 256, out string wgsl, out uint bytes));

        Assert.Equal((uint)WgslGridFold.ParameterBlock, bytes);
        Assert.DoesNotContain("sl_params_", wgsl, StringComparison.Ordinal);
        Assert.Contains($"sl_imm.w[{WgslGridFold.FirstWord / 4 + 4}]", wgsl, StringComparison.Ordinal);
    }

    [Fact]
    public void BlocksBeyondTheDeviceLimitKeepTheBuffer()
    {
        Assert.False(WgslImmediates.TryApply(Kernel, 12, out string wgsl, out uint bytes));

        Assert.Equal(Kernel, wgsl);
        Assert.Equal(0u, bytes);
    }

    // Any other read of the parameter array (a computed index) keeps the kernel on the parameter buffer.
    [Fact]
    public void OtherParameterReadsKeepTheBuffer()
    {
        string kernel = Kernel.Replace("sl_params_Params_0_0[(u32(12))/4]", "sl_params_Params_0_0[gid_0.x]", StringComparison.Ordinal);

        Assert.False(WgslImmediates.TryApply(kernel, 256, out string wgsl, out _));
        Assert.Equal(kernel, wgsl);
    }

    [Fact]
    public void KernelsWithoutParametersAreLeftAlone()
    {
        string kernel = Kernel.Replace("@binding(0) @group(0) var<storage, read> sl_params_Params_0_0 : array<u32>;", "", StringComparison.Ordinal);

        Assert.False(WgslImmediates.TryApply(kernel, 256, out _, out _));
    }
}
