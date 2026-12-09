using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>A Metal segment releases each lazily derived weight's host copy after copying it (#1895): <see cref="DerivedWeightUploadCheck"/>.</summary>
public sealed class DerivedWeightUploadTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void DerivedWeightsAreProducedOnceAndReleasedAfterTheUpload(bool f16, bool produceAfterUpload)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        DerivedWeightUploadCheck.Run(device, f16 ? DataType.F16 : DataType.F32, produceAfterUpload);
    }
}
