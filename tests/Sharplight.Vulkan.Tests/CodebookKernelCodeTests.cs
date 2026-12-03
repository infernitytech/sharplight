using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The additive codebook (AQLM) product kernel (<c>codebook.slang</c>, #186) compiles to SPIR-V, CUDA C++ and Metal without a device in the
/// forms GraphLowerer.Codebook.cs writes: one or several codebooks, 1 / 2 / 4-byte codes, f16 / bf16 codebooks, f32 / f16 / bf16 scales,
/// out groups above one, the vector loads on and off, the decode (1 row) and prompt (8 rows) tiles. The products themselves are checked
/// against the dense path by the Families suite's <c>AqlmCodebookTests</c> on a device.
/// </summary>
public sealed class CodebookKernelCodeTests
{
    private static readonly ShaderTarget[] Targets = [ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal];

    [Fact]
    public void CodebookKernelCompilesToEveryCodeTarget()
    {
        var compiler = new SlangCompiler();
        var forms = new[]
        {
            (C: 1, S: 65536, OG: 1, IG: 8, CodeBytes: 2, Bf16: false, Scale: 1, Vec: true, Tile: 1),
            (C: 2, S: 256, OG: 1, IG: 8, CodeBytes: 1, Bf16: false, Scale: 0, Vec: true, Tile: 8),
            (C: 4, S: 64, OG: 2, IG: 8, CodeBytes: 1, Bf16: false, Scale: 1, Vec: false, Tile: 8),
            (C: 1, S: 1024, OG: 1, IG: 8, CodeBytes: 4, Bf16: true, Scale: 2, Vec: true, Tile: 1),
            (C: 1, S: 256, OG: 1, IG: 4, CodeBytes: 2, Bf16: true, Scale: 0, Vec: false, Tile: 8),
        };
        foreach (var f in forms)
        {
            var macros = new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["SG"] = "32", ["CB_N"] = "64", ["CB_K"] = "128", ["CB_C"] = $"{f.C}", ["CB_S"] = $"{f.S}", ["CB_OG"] = $"{f.OG}", ["CB_IG"] = $"{f.IG}",
                ["CB_CODE_BYTES"] = $"{f.CodeBytes}", ["CB_BF16"] = f.Bf16 ? "1" : "0", ["CB_SCALE"] = $"{f.Scale}", ["CB_TT"] = $"{f.Tile}",
                ["CB_WARPS"] = "4", ["CB_VEC"] = f.Vec ? "1" : "0", ["CB_XVEC"] = f.IG % 4 == 0 ? "1" : "0",
            };
            foreach (var target in Targets)
            {
                var kernel = compiler.CompileLibrary("codebook.slang", "codebook_matmul", target, macros, null, TestContext.Current.CancellationToken);
                Assert.True(kernel.Code.Length > 0, $"codebook_matmul {target} {f}");
            }
        }
    }
}
