using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The split-K matvecs over Q4_0 half-block steps (#71, CUDA C++ only since #436, forced on here for SPIR-V and Metal too; <c>MV_Q4_HALF</c> 2, #2478, unpacks the codes four at a time:
/// matmul.slang <c>load_step</c> / <c>step_x</c>, <c>MV_STEP_GROUPS</c> 2), over NVFP4 sub-block steps (<c>MV_FP4_SUB</c>, #1311: Metal
/// Apple10's default; NVFP4, NVFP4_GS and the planar forms), over Q4_1_G64 run steps (<c>MV_G64_SUB</c> 1 to 3, #2465, #2473: Metal Apple10's default is 3), over Q4_K / Q5_K / Q6_K run steps (<c>MV_KQ_SUB</c> 1 to 4, #2474, #2478, #2476), over Q8_1_G64 / Q8_1B_G64 / Q6_1_G64 steps with the codes unpacked four at a time (<c>MV_G64B_SUB</c> 1 and 2, #2486) and the
/// per-group step of the other formats compile to SPIR-V, CUDA C++ and Metal without a device (several columns and rows per
/// workgroup, the multi-output q / k / v form; the dual form needs a generated epilogue and is covered by DualGemmTests), so a host without a working Vulkan driver still checks the SPIR-V side.
/// </summary>
public sealed class MatvecStepKernelCodeTests
{
    private const int Q4_0 = 2001;
    private const int Q8_0 = 8;
    private const int Nvfp4 = 40;
    private const int Nvfp4Gs = 60;
    private const int Nvfp4P = 140;
    private const int Nvfp4PGs = 141;
    private const int Q4_1G64 = 69;
    private const int Q4K = 12;
    private const int Q5K = 13;
    private const int Q6K = 14;
    private const int Q8_1G64 = 70;
    private const int Q8_1BG64 = 71;
    private const int Q6_1G64 = 72;

    [Fact]
    public void KernelsCompileToSpirVCudaAndMetal()
    {
        var compiler = new SlangCompiler();
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal })
        {
            // Q4_0: both step forms on every target (MV_Q4_HALF's default depends on the target); the NVFP4 forms with MV_FP4_SUB (the same switch).
            foreach (var (format, half) in new[] { (Q4_0, "0"), (Q4_0, "1"), (Q4_0, "2"), (Q8_0, "0"), (Nvfp4, "1"), (Nvfp4Gs, "1"), (Nvfp4P, "1"), (Nvfp4PGs, "1"), (Q4_1G64, "1"), (Q4_1G64, "2"), (Q4_1G64, "3"), (Q4K, "1"), (Q4K, "2"), (Q4K, "3"), (Q4K, "4"), (Q5K, "1"), (Q5K, "2"), (Q5K, "3"), (Q5K, "4"), (Q6K, "1"), (Q6K, "2"), (Q6K, "3"), (Q6K, "4"), (Q8_1G64, "1"), (Q8_1G64, "2"), (Q8_1BG64, "1"), (Q8_1BG64, "2"), (Q6_1G64, "1"), (Q6_1G64, "2") })
            {
                foreach (var (cols, rows) in new[] { (1, 1), (1, 2), (4, 2), (8, 1) })
                {
                    var m = Macros(format);
                    m[StepMacro(format)] = half;
                    m["MV_COLS"] = $"{cols}";
                    m["MV_SK_ROWS"] = $"{rows}";
                    m["MV_FMA_CHAIN"] = rows > 1 ? "1" : "0";
                    Assert.True(compiler.CompileLibrary("matmul.slang", "matvec_sk", target, m, null, TestContext.Current.CancellationToken).Code.Length > 0, $"matvec_sk {format} {cols} {rows} {target}");
                }

                // The rows-per-SIMD-group matvec takes the Q4_1_G64 run step too (#2465).
                if (format == Q4_1G64)
                {
                    foreach (int cols in new[] { 1, 4 })
                    {
                        var nr = Macros(format);
                        nr[StepMacro(format)] = half;
                        nr["MV_COLS"] = $"{cols}";
                        Assert.True(compiler.CompileLibrary("matmul.slang", "matvec_nr", target, nr, null, TestContext.Current.CancellationToken).Code.Length > 0, $"matvec_nr {format} {cols} {target}");
                    }
                }

                // One row, one row with the members' bias rows (MULTI_BIAS, #60) and a row-invariant bucket of 4 columns (#156).
                foreach (var (cols, bias) in new[] { (1, false), (1, true), (4, false) })
                {
                    var multi = Macros(format);
                    multi[StepMacro(format)] = half;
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

    private static string StepMacro(int format) => format switch
    {
        Q4_0 => "MV_Q4_HALF",
        Q4_1G64 => "MV_G64_SUB",
        Q4K or Q5K or Q6K => "MV_KQ_SUB",
        Q8_1G64 or Q8_1BG64 or Q6_1G64 => "MV_G64B_SUB",
        _ => "MV_FP4_SUB",
    };

    private static Dictionary<string, string> Macros(int format) => new()
    {
        ["SG"] = "32", ["WFMT"] = $"{format}", ["K"] = "3072", ["N"] = "3072", ["X_STRIDE"] = "3072", ["Y_STRIDE"] = "3072",
        ["ROW_BYTES"] = $"{RowBytes(format)}ull", ["MV_SK_SG"] = "4",
    };

    private static int RowBytes(int format) => format switch
    {
        Q4_0 => 3072 / 32 * 18,
        Nvfp4 or Nvfp4P or Q4_1G64 => 3072 / 64 * 36,
        Nvfp4Gs or Nvfp4PGs => 3072 / 64 * 40,
        Q4K => 3072 / 256 * 144,
        Q5K => 3072 / 256 * 176,
        Q6K => 3072 / 256 * 210,
        Q8_1G64 or Q8_1BG64 => 3072 / 64 * 68,
        Q6_1G64 => 3072 / 64 * 52,
        _ => 3072 / 32 * 34,
    };
}
