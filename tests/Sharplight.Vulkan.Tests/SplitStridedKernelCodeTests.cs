using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The per-call split of bmm operands (<c>split_strided</c>, data.slang, #464) compiles to SPIR-V and CUDA C++ without a device in
/// each of its forms (activation / weight layout, three parts / hi only, rows or values contiguous), so a host without a working Vulkan
/// driver still checks the SPIR-V side.
/// </summary>
public sealed class SplitStridedKernelCodeTests
{
    [Theory]
    [InlineData(true, false, true)]
    [InlineData(false, false, true)]
    [InlineData(true, true, false)]
    [InlineData(false, true, false)]
    public void CompilesToSpirVAndCuda(bool activationLayout, bool hiOnly, bool rowsFast)
    {
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32",
            ["R"] = "4001",
            ["K"] = "96",
            ["SR"] = rowsFast ? "1" : "96",
            ["SKS"] = rowsFast ? "4001" : "1",
            ["ROWS_FAST"] = rowsFast ? "1" : "0",
            ["SPLIT_X"] = activationLayout ? "1" : "0",
            ["ALPHA"] = "0.0625",
        };
        if (hiOnly)
        {
            macros["SPLIT_PARTS"] = "1";
        }

        var compiler = new SlangCompiler();
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            var kernel = compiler.CompileLibrary("data.slang", "split_strided", target, macros, null, TestContext.Current.CancellationToken);
            Assert.True(kernel.Code.Length > 0, $"{target}");
        }
    }
}
