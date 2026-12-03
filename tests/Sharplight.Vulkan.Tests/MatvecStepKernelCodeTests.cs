using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The split-K matvecs over Q4_0 half-block steps (#71, CUDA C++ only since #436, forced on here for SPIR-V and Metal too:
/// matmul.slang <c>load_step</c> / <c>step_x</c>, <c>MV_STEP_GROUPS</c> 2) and the
/// per-group step of the other formats compile to SPIR-V, CUDA C++ and Metal without a device (several columns and rows per
/// workgroup, the multi-output q / k / v form; the dual form needs a generated epilogue and is covered by DualGemmTests), so a host without a working Vulkan driver still checks the SPIR-V side.
/// </summary>
public sealed class MatvecStepKernelCodeTests
{
    private const int Q4_0 = 2001;
    private const int Q8_0 = 8;

    [Fact]
    public void KernelsCompileToSpirVCudaAndMetal()
    {
        var compiler = new SlangCompiler();
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal })
        {
            // Q4_0: both step forms on every target (MV_Q4_HALF's default depends on the target).
            foreach (var (format, half) in new[] { (Q4_0, "0"), (Q4_0, "1"), (Q8_0, "0") })
            {
                foreach (var (cols, rows) in new[] { (1, 1), (1, 2), (4, 2), (8, 1) })
                {
                    var m = Macros(format);
                    m["MV_Q4_HALF"] = half;
                    m["MV_COLS"] = $"{cols}";
                    m["MV_SK_ROWS"] = $"{rows}";
                    m["MV_FMA_CHAIN"] = rows > 1 ? "1" : "0";
                    Assert.True(compiler.CompileLibrary("matmul.slang", "matvec_sk", target, m, null, TestContext.Current.CancellationToken).Code.Length > 0, $"matvec_sk {format} {cols} {rows} {target}");
                }

                // One row, one row with the members' bias rows (MULTI_BIAS, #60) and a row-invariant bucket of 4 columns (#156).
                foreach (var (cols, bias) in new[] { (1, false), (1, true), (4, false) })
                {
                    var multi = Macros(format);
                    multi["MV_Q4_HALF"] = half;
                    multi["MV_COLS"] = $"{cols}";
                    multi["MULTI"] = "3";
                    multi["MVM_WG1"] = "768";
                    multi["MVM_WG2"] = "1024";
                    multi["MVM_PART"] = $"{Math.Max(16, 8 * 2 * cols)}";
                    if (bias)
                    {
                        multi["MULTI_BIAS"] = "1";
                    }

                    for (int i = 0; i < 3; i++)
                    {
                        multi[$"MVM_SG{i}"] = "4";
                        multi[$"MVM_R{i}"] = "2";
                        multi[$"MVM_N{i}"] = "3072";
                        multi[$"MVM_YS{i}"] = "3072";
                    }

                    Assert.True(compiler.CompileLibrary("matmul.slang", "matvec_sk_multi", target, multi, null, TestContext.Current.CancellationToken).Code.Length > 0,
                        $"matvec_sk_multi {format} {cols} columns{(bias ? " +bias" : "")} {target}");
                }
            }
        }
    }

    private static Dictionary<string, string> Macros(int format) => new()
    {
        ["SG"] = "32", ["WFMT"] = $"{format}", ["K"] = "3072", ["N"] = "3072", ["X_STRIDE"] = "3072", ["Y_STRIDE"] = "3072",
        ["ROW_BYTES"] = $"{3072 / 32 * (format == Q4_0 ? 18 : 34)}ull", ["MV_SK_SG"] = "4",
    };
}
