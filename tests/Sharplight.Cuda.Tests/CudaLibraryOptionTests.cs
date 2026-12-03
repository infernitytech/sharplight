using Sharplight.Cuda.Interop;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// <see cref="CudaProviderOptions.RuntimeDirectory"/> / <see cref="CudaProviderOptions.BlasDirectory"/> (#1091): the libraries are looked up once
/// per process, so a directory set afterwards fails. Needs no GPU.
/// </summary>
public sealed class CudaLibraryOptionTests
{
    [Fact]
    public void ADifferentDirectoryAfterTheLookupThrows()
    {
        _ = CudaLibraries.BlasDirectories().ToList();
        string other = Path.Combine(Path.GetTempPath(), $"cuda-option-{Guid.NewGuid():N}");
        Assert.Throws<InvalidOperationException>(() => new CudaProvider(new CudaProviderOptions { RuntimeDirectory = other }));
        Assert.Throws<InvalidOperationException>(() => new CudaProvider(new CudaProviderOptions { BlasDirectory = other }));
        _ = new CudaProvider();
    }
}
