using Sharplight.Distributed.Protocol;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Distributed.Tests;

/// <summary>The compile options a coordinator sends with a segment arrive unchanged, the matmul kernel overrides included.</summary>
public class CompileOptionsCodecTests
{
    [Fact]
    public void MatMulKernelOverridesRoundTrip()
    {
        var options = new CompileOptions
        {
            MaxTokens = 300,
            ExactSingleRowActivations = false,
            MatrixPrecision = MatrixPrecision.Full,
            MatMulKernels = new MatMulKernelOptions
            {
                Int8GemmFormats = new HashSet<DataType> { DataType.Q4_K, DataType.Q8_0 },
                Int8GemmLargeOnlyFormats = new HashSet<DataType>(),
                PreferWorkgroupMatrixGemm = true,
            },
        };
        var back = RoundTrip(options);
        Assert.Equal(300, back.MaxTokens);
        Assert.False(back.ExactSingleRowActivations);
        Assert.Equal(MatrixPrecision.Full, back.MatrixPrecision);
        var kernels = Assert.IsType<MatMulKernelOptions>(back.MatMulKernels);
        Assert.True(kernels.Int8GemmFormats!.SetEquals([DataType.Q4_K, DataType.Q8_0]));
        Assert.Empty(kernels.Int8GemmLargeOnlyFormats!);
        Assert.True(kernels.PreferWorkgroupMatrixGemm);
    }

    [Fact]
    public void UnsetOverridesStayUnset()
    {
        Assert.Null(RoundTrip(new CompileOptions()).MatMulKernels);
        var kernels = RoundTrip(new CompileOptions { MatMulKernels = new MatMulKernelOptions() }).MatMulKernels;
        Assert.NotNull(kernels);
        Assert.Null(kernels.Int8GemmFormats);
        Assert.Null(kernels.Int8GemmLargeOnlyFormats);
        Assert.Null(kernels.PreferWorkgroupMatrixGemm);
    }

    /// <summary>The per-load performance overrides of #1966 reach the worker's compilation, unset ones as unset.</summary>
    [Fact]
    public void PerformanceOverridesRoundTrip()
    {
        Assert.Equal(PerformanceOptions.Default, RoundTrip(new CompileOptions()).Performance);
        var performance = new PerformanceOptions { Bf16ResidualStream = false, Bf16ProjectionOutputs = true, FusedAttentionGate = false };
        Assert.Equal(performance, RoundTrip(new CompileOptions { Performance = performance }).Performance);
    }

    private static CompileOptions RoundTrip(CompileOptions options)
    {
        var w = new PayloadWriter();
        CompileOptionsCodec.Write(w, options);
        var r = new PayloadReader(w.WrittenSpan.ToArray());
        var back = CompileOptionsCodec.Read(r, sharedWeights: null, diskExperts: null, CancellationToken.None);
        Assert.True(r.AtEnd);
        return back;
    }
}
