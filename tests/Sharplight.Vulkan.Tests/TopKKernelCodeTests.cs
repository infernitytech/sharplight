using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// <c>topk_rows_sg</c> (#435: subgroup shuffles, prefix sums and shared-memory atomics with results) compiles to SPIR-V and CUDA C++
/// without a device, in the forms GraphLowerer.TopK.cs writes: rows in registers or re-read, a symbolic k and length, subgroups of 16-64.
/// Hosts without a working Vulkan driver still check its SPIR-V side.
/// </summary>
public sealed class TopKKernelCodeTests
{
    [Theory]
    [InlineData(24000, 300, 1024, 24, false, 32)]
    [InlineData(8400, 300, 1024, 9, false, 32)]
    [InlineData(100000, 300, 1024, 0, false, 32)]
    [InlineData(700, 200, 512, 0, true, 32)]
    [InlineData(2000, 100, 256, 8, false, 64)]
    [InlineData(2000, 100, 256, 8, false, 16)]
    public void TopKRowsSgCompiles(long len, long k, int wg, long rowKeys, bool dynamic, int sg)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["SG"] = $"{sg}", ["LEN"] = $"{len}", ["K"] = $"{k}", ["INNER"] = "1", ["LARGEST"] = "1", ["WG"] = $"{wg}", ["P2"] = "512",
            ["DYNAMIC"] = dynamic ? "1" : "0", ["ROW_KEYS"] = $"{rowKeys}",
        };
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource })
        {
            var kernel = compiler.CompileLibrary("topk.slang", "topk_rows_sg", target, macros);
            Assert.True(kernel.Code.Length > 0, $"len={len} k={k} wg={wg} {target}");
        }
    }
}
