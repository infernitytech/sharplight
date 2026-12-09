using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>A CUDA segment releases each lazily derived weight's host copy after uploading it (#1895): <see cref="DerivedWeightUploadCheck"/>.</summary>
public sealed class DerivedWeightUploadTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void DerivedWeightsAreProducedOnceAndReleasedAfterTheUpload(bool f16, bool produceAfterUpload)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        DerivedWeightUploadCheck.Run(device, f16 ? DataType.F16 : DataType.F32, produceAfterUpload);
    }
}
