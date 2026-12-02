using Sharplight.Cuda.Interop;
using Sharplight.Runtime;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// CUDA results that leave the context unusable (sticky errors) are device losses (#668): the provider throws <see cref="DeviceLostException"/>
/// with the driver's code inside, other failures stay <see cref="CudaException"/>. Needs no GPU.
/// </summary>
public sealed class CudaDeviceLostTests
{
    [Theory]
    [InlineData(46)]    // device unavailable
    [InlineData(214)]   // uncorrectable ECC error
    [InlineData(700)]   // illegal address
    [InlineData(702)]   // launch timeout
    [InlineData(715)]   // illegal instruction
    [InlineData(719)]   // launch failed
    [InlineData(999)]   // unknown
    public void StickyResults_AreDeviceLosses(int result)
    {
        Assert.True(CudaApi.LeavesContextUnusable(result));
        var lost = Assert.IsType<DeviceLostException>(CudaApi.Failure(result, "CUDA launch failed"));
        Assert.Equal(result, Assert.IsType<CudaException>(lost.InnerException).Result);
        Assert.Contains("CUDA launch failed", lost.Message);
    }

    [Theory]
    [InlineData(1)]     // invalid value
    [InlineData(2)]     // out of memory
    [InlineData(209)]   // no binary for the GPU
    [InlineData(218)]   // invalid PTX
    public void OtherResults_StayCudaExceptions(int result)
    {
        Assert.False(CudaApi.LeavesContextUnusable(result));
        Assert.Equal(result, Assert.IsType<CudaException>(CudaApi.Failure(result, "CUDA call failed")).Result);
    }
}
