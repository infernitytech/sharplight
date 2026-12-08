using System.Diagnostics;
using System.Text;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The residual add of a fused <c>[Add]+RmsNorm</c> in the producing GEMM's store (#1149), lowered for CUDA through NVRTC without a device
/// (which compiles every kernel, the residual forms of <c>gemm_f16_native.cu</c>, <c>gemm_fp8_native.cu</c> and, for
/// compute capability 12.0, <c>gemm_fp8_tma.cu</c>, the f16 GEMM's tensor-copy forms and the FP4 GEMM's <c>F4_RES</c> forms, #1554): both projections of two chained sublayers run as
/// "+residual" launches, and their norms stay one launch each. Bit-identity with the plain form on a device: <c>ResidualGemmTests</c>.
/// With the bf16 residual stream (#1483; the default since #1944, <c>SHARPLIGHT_RESIDUAL_BF16=0</c> in <see cref="F32ResidualFormsCompile"/>) the first projection stores
/// s1 as bf16 (<c>RES16_OUT</c>) and the second reads it so (<c>RES16_IN</c>), on the FP4 GEMM too (#1944) — by default for the FP8 / NVFP4
/// stores under every precision but Full, for the bf16-weight store only under Fast / Reduced (Strict keeps dense BF16 models f32).
/// </summary>
public sealed class ResidualGemmCodeTests
{
    [Theory]
    [InlineData(89, "bf16", 1024, MatrixPrecision.Strict)]
    [InlineData(89, "f8e4m3_b128", 1024, MatrixPrecision.Strict)]
    [InlineData(120, "bf16", 4096, MatrixPrecision.Strict)]
    [InlineData(120, "bf16", 4096, MatrixPrecision.Fast)]
    [InlineData(120, "f8e4m3_b128", 4096, MatrixPrecision.Strict)]
    [InlineData(120, "nvfp4_gs", 1024, MatrixPrecision.Strict)]
    [InlineData(120, "nvfp4", 4096, MatrixPrecision.Strict)]
    public void ProjectionsAddTheResidualInTheirStore(int computeCapability, string format, int k, MatrixPrecision precision)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ResidualGemm && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue, "SHARPLIGHT_RESIDUAL_GEMM=0");
        bool bf16Store = LowerTwoSublayers(computeCapability, format, k, new CompileOptions { MaxTokens = 2048, MatrixPrecision = precision });

        // #1483 / #1944: the first projection's residual store rounds the sum to bf16 (the only bf16 conversion in a residual form) — by
        // default on FP8 / NVFP4 weights, on bf16 weights not under Strict.
        Assert.Equal(Sharplight.Shaders.DiagnosticSwitches.ResidualBf16 ?? (format != "bf16" || precision != MatrixPrecision.Strict), bf16Store);
    }

    /// <summary>
    /// #1966: a load's <see cref="PerformanceOptions.Bf16ResidualStream"/> forces the residual stream either way against the precision's default
    /// (f32 for FP8 weights under Strict, bf16 for bf16 weights under Strict), unless <c>SHARPLIGHT_RESIDUAL_BF16</c> overrides the process.
    /// </summary>
    [Theory]
    [InlineData("f8e4m3_b128", false)]
    [InlineData("bf16", true)]
    public void LoadOptionForcesTheResidualStream(string format, bool bf16)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ResidualGemm && !Sharplight.Shaders.DiagnosticSwitches.NoMatMulEpilogue, "SHARPLIGHT_RESIDUAL_GEMM=0");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.ResidualBf16 is not null, "SHARPLIGHT_RESIDUAL_BF16 overrides the load option.");
        var options = new CompileOptions
        {
            MaxTokens = 2048,
            MatrixPrecision = MatrixPrecision.Strict,
            Performance = new PerformanceOptions { Bf16ResidualStream = bf16 },
        };
        Assert.Equal(bf16, LowerTwoSublayers(120, format, 4096, options));
    }

    /// <summary>
    /// Lowers two chained sublayers (projection + residual add + RmsNorm) for compute capability <paramref name="computeCapability"/>, checks that
    /// both projections add the residual in their store and every residual form compiles, and returns whether the first projection's residual
    /// store rounds the sum to bf16.
    /// </summary>
    private static bool LowerTwoSublayers(int computeCapability, string format, int k, CompileOptions compile)
    {
        const int Hidden = 512;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        var r = tg.InF("r", TG.T, Hidden);
        var type = DataType.Get(format);
        var s1 = b.Add(r, b.MatMul(x, tg.RandW("w1", type, 0.03f, Hidden, k)));
        var n1 = b.RmsNorm(s1, tg.RandW("nw1", DataType.F32, 1f, Hidden), 1e-6f);
        var s2 = b.Add(s1, b.MatMul(n1, tg.RandW("w2", type, 0.03f, Hidden, Hidden)));
        var n2 = b.RmsNorm(s2, tg.RandW("nw2", DataType.F32, 1f, Hidden), 1e-6f);
        b.Output("n2", n2);
        b.Output("s2", s2);
        var graph = b.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x, r], Outputs = [n2, s2], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(computeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            // The block-scaled MMAs depend on the driver (CudaDeviceProperties.Features), not only on the compute capability.
            Features = DeviceFeatures.Effective(computeCapability / 10 == 12
                ? new HashSet<string>(CudaDeviceProperties.FeaturesFor(computeCapability)) { DeviceFeatures.BlockScaledFp8, DeviceFeatures.BlockScaledFp4 }
                : CudaDeviceProperties.FeaturesFor(computeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = computeCapability == 89 ? 128 : 188,
            Compile = compile,
        });

        var names = program.Launches.Select(l => l.Name).ToList();
        string all = string.Join("; ", names);
        Assert.True(names.Count(n => n.StartsWith($"matmul", StringComparison.Ordinal) && n.Contains("+residual", StringComparison.Ordinal)
            && n.Contains($"[{k}→{Hidden}]", StringComparison.Ordinal)) >= 1, all);
        Assert.True(names.Count(n => n.StartsWith($"matmul", StringComparison.Ordinal) && n.Contains("+residual", StringComparison.Ordinal)
            && n.Contains($"[{Hidden}→{Hidden}]", StringComparison.Ordinal)) >= 1, all);
        Assert.Equal(2, names.Count(n => n == "fused[Add]+RmsNorm"));
        // The kernels compile in the background: every residual form must compile to PTX.
        foreach (var variant in program.Launches.Where(l => l.Name.Contains("+residual", StringComparison.Ordinal)).SelectMany(l => l.Variants))
        {
            Assert.NotEmpty(variant.Kernel.Code);
        }

        return program.Launches.Where(l => l.Name.Contains($"[{k}→{Hidden}]", StringComparison.Ordinal) && l.Name.Contains("+residual", StringComparison.Ordinal))
            .SelectMany(l => l.Variants).Any(v => Encoding.UTF8.GetString(v.Kernel.Code).Contains("cvt.rn.bf16.f32", StringComparison.Ordinal));
    }

    /// <summary>
    /// <see cref="ProjectionsAddTheResidualInTheirStore"/> in a child run with the f32 residual stream (<c>SHARPLIGHT_RESIDUAL_BF16=0</c>; bf16 is the
    /// default since #1944): every form compiles and none rounds to bf16.
    /// </summary>
    [Fact]
    public async Task F32ResidualFormsCompile()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.ResidualBf16 is false, "This is the child run.");
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(ResidualGemmCodeTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(ResidualGemmCodeTests).FullName}.{nameof(ProjectionsAddTheResidualInTheirStore)}");
        info.Environment["SHARPLIGHT_RESIDUAL_BF16"] = "0";
        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = await process.StandardOutput.ReadToEndAsync(TestContext.Current.CancellationToken);
        await process.WaitForExitAsync(TestContext.Current.CancellationToken);
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{await stderr}");
        Assert.Contains("Total: 7,", output);
        Assert.Contains("Failed: 0,", output);
        Assert.Contains("Skipped: 0,", output);
    }
}
