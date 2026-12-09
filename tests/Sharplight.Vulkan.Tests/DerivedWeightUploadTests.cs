using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The provider under test (Vulkan, or CUDA / Metal with <c>SHARPLIGHT_TEST_PROVIDER</c>) releases each lazily derived weight's host copy after
/// uploading it (#1895): <see cref="DerivedWeightUploadCheck"/>.
/// </summary>
public sealed class DerivedWeightUploadTests
{
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void DerivedWeightsAreProducedOnceAndReleasedAfterTheUpload(bool f16, bool produceAfterUpload)
    {
        Gpu.Require();
        DerivedWeightUploadCheck.Run(Gpu.Device!, f16 ? DataType.F16 : DataType.F32, produceAfterUpload);
    }
}
