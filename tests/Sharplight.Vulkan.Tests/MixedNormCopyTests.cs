using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A pre-norm read by an fp8 projection and by narrow 16-bit projections (#1214: a gated DeltaNet layer's in-projection and its β / α
/// projections, which <see cref="NarrowProductMerging"/> joins into one product): from the prefill copy rows on, the norm writes the fp8
/// GEMM's E4M3 rows and the f16 copy of the 16-bit GEMM itself (<c>SHARPLIGHT_NORM_MIXED_COPIES</c>) instead of a <c>quantize_fp8</c> and
/// a <c>to_f16</c> launch reading its f32 rows. Checked against the CPU, bit for bit against the separate conversions (child runs with the
/// switch on and off), and in the lowering (no <c>x→fp8</c> / <c>x→f16</c> launch at prefill sizes).
/// </summary>
public sealed class MixedNormCopyTests
{
    private const string OutVariable = "SL_TEST_MIXED_COPY_OUT";
    private const int Hidden = 1024;
    private const int Wide = 512;
    private const int Heads = 48;

    private static (TG Tg, Value X) Build()
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Hidden);
        var h = b.RmsNorm(x, tg.RandW("nw", DataType.F32, 1f, Hidden), 1e-6f);
        var w = tg.W("w_in", DataType.F8E4M3_B128, new Shape(Wide, Hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)Wide * Hidden, 71, 0.05f));
        var beta = tg.RandW("w_beta", DataType.BF16, 0.05f, Heads, Hidden);
        var alpha = tg.RandW("w_alpha", DataType.BF16, 0.05f, Heads, Hidden);
        b.Output("y", b.MatMul(h, w));
        b.Output("beta", b.Sigmoid(b.MatMul(h, beta)));
        b.Output("alpha", b.Softplus(b.MatMul(h, alpha)));
        return (tg, x);
    }

    /// <summary>GPU against the CPU (the GEMMs' E4M3 / f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(8)]
    [InlineData(40)]
    [InlineData(300)]
    public void NormIntoFp8AndHalfProjections(int t)
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        var (tg, x) = Build();
        var step = new Step(t, 0, (x, Rnd.F((long)t * Hidden, 3)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512, allowReducedPrecision: true)[0];
        var want = Diff.RunCpu(graph, [step], maxTokens: 512)[0];
        double scale = want.Max(v => Math.Abs((double)v));
        for (int i = 0; i < got.Length; i++)
        {
            Assert.True(Math.Abs(got[i] - want[i]) <= 0.05 * scale, $"T={t}: [{i}] {got[i]} vs {want[i]} (largest output {scale})");
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{t}", MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
        }
    }

    /// <summary>The norm-written E4M3 rows and f16 copy are the ones the separate conversions write: the outputs are bit-identical with the switch on and off.</summary>
    [Fact]
    public void NormWrittenCopiesMatchSeparateConversions()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-mixed-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "norm"), ["SHARPLIGHT_NORM_MIXED_COPIES"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_NORM_MIXED_COPIES"] = "0" });
            foreach (int t in new[] { 8, 40, 300 })
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate.{t}")), File.ReadAllBytes(Path.Combine(dir, $"norm.{t}")));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device) of the merged graph: one product for β and α, and prefill steps convert no x for either
    /// GEMM (with <c>SHARPLIGHT_NORM_MIXED_COPIES=0</c> they launch an <c>x→fp8</c> and an <c>x→f16</c> conversion).
    /// </summary>
    [Fact]
    public void PrefillStepsLaunchNoConversion()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NormMixedCopies && Sharplight.Shaders.DiagnosticSwitches.NormPrefillCopy, "SHARPLIGHT_NORM_MIXED_COPIES / norm prefill copies off");
        var translator = new NvrtcTranslator(89);
        var (tg, _) = Build();
        var graph = NarrowProductMerging.Merge(tg.B.Build());
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixBF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16,
                    DeviceFeatures.BFloat16, DeviceFeatures.SubgroupOps, DeviceFeatures.MatrixFp8, DeviceFeatures.Float8, DeviceFeatures.NativeGemmFp8,
                    DeviceFeatures.NativeGemmF16 },
                MaxSharedMemory = 101376,
                ComputeUnits = 128,
                Compile = new CompileOptions { MaxTokens = 512, MatrixPrecision = MatrixPrecision.Reduced },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        Assert.Contains(program.Launches, l => l.Name.Contains($"[{Hidden}→{2 * Heads}]", StringComparison.Ordinal));
        Assert.DoesNotContain(program.Launches, l => l.Name.Contains($"[{Hidden}→{Heads}]", StringComparison.Ordinal));
        foreach (int rows in new[] { 40, 300 })
        {
            var names = Selected(rows);
            Assert.DoesNotContain(names, n => n.Contains("x→fp8", StringComparison.Ordinal));
            Assert.DoesNotContain(names, n => n.Contains("x→f16", StringComparison.Ordinal));
        }
    }

    private static void RunChild(Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(MixedNormCopyTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(MixedNormCopyTests).FullName}.{nameof(NormIntoFp8AndHalfProjections)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 3,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
