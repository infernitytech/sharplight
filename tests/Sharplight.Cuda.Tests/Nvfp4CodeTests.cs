using Sharplight.Shaders;

namespace Sharplight.Cuda.Tests;

/// <summary>The RoundNvfp4 kernel through NVRTC, which needs no GPU.</summary>
public sealed class Nvfp4CodeTests
{
    [Fact]
    public void KernelCompilesToPtx()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var compiler = new SlangCompiler(new NvrtcTranslator(75));

        var kernel = compiler.CompileLibrary("nvfp4.slang", "main", ShaderTarget.Ptx, new Dictionary<string, string> { ["SG"] = "32" }, null, TestContext.Current.CancellationToken);

        Assert.NotEmpty(kernel.Code);
    }
}
