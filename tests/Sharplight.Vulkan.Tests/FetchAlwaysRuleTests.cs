using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// gemm_cm2's unconditional K-loop prefetch (<c>GEMM_FETCH_ALWAYS</c>, #190 / #515, benchmarks.md sections 241 / 347): where
/// <see cref="GraphLowerer.FetchAlwaysRule"/> takes it per target, GPU family, weight format and split-K slice length.
/// </summary>
public sealed class FetchAlwaysRuleTests
{
    [Theory]
    // CUDA, Blackwell (and other non-Ada GPUs): MXFP4 / Q4_K unsplit or with slices of at most 48 steps.
    [InlineData("ptx", "mxfp4", 80, 1, false, true)]
    [InlineData("ptx", "mxfp4", 40, 2, false, true)]
    [InlineData("ptx", "mxfp4", 136, 2, false, false)]
    [InlineData("ptx", "q4_k", 48, 4, false, true)]
    [InlineData("ptx", "q4_k", 56, 4, false, false)]
    [InlineData("ptx", "q6_k", 80, 1, false, false)]
    [InlineData("ptx", "f16", 80, 1, false, false)]
    // CUDA, Ada: MXFP4 at every split, Q4_K only unsplit.
    [InlineData("ptx", "mxfp4", 136, 2, true, true)]
    [InlineData("ptx", "mxfp4", 56, 4, true, true)]
    [InlineData("ptx", "q4_k", 224, 1, true, true)]
    [InlineData("ptx", "q4_k", 16, 4, true, false)]
    [InlineData("ptx", "q4_k", 40, 2, true, false)]
    [InlineData("ptx", "q6_k", 80, 1, true, false)]
    // Vulkan on NVIDIA: f16 / bf16 only.
    [InlineData("spirv", "f16", 80, 1, false, true)]
    [InlineData("spirv", "bf16", 136, 2, false, true)]
    [InlineData("spirv", "mxfp4", 32, 2, false, false)]
    [InlineData("spirv", "q4_k", 64, 1, false, false)]
    [InlineData("spirv", "q8_0", 64, 2, false, false)]
    public void TakesTheMeasuredForms(string target, string type, long sliceSteps, int kSplit, bool ada, bool expected)
    {
        var t = target == "ptx" ? ShaderTarget.Ptx : ShaderTarget.SpirV;
        Assert.Equal(expected, GraphLowerer.FetchAlwaysRule(t, DataType.Get(type), sliceSteps, kSplit, ada, nvidiaMatrices: target == "spirv"));
    }

    [Fact]
    public void OtherVulkanDevicesAndMetalKeepTheConditionalPrefetch()
    {
        Assert.False(GraphLowerer.FetchAlwaysRule(ShaderTarget.SpirV, DataType.F16, 80, 1, ada: false, nvidiaMatrices: false));
        Assert.False(GraphLowerer.FetchAlwaysRule(ShaderTarget.Metal, DataType.F16, 80, 1, ada: false, nvidiaMatrices: true));
        Assert.False(GraphLowerer.FetchAlwaysRule(ShaderTarget.Metal, DataType.MXFP4, 80, 1, ada: false, nvidiaMatrices: false));
    }
}
