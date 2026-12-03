using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A per-head gated RmsNorm read through a reshape as one row of an fp8 output projection (#1117, the gated DeltaNet layer's
/// output): from the prefill copy rows on, the norm writes the GEMM's E4M3 rows itself, each head's 128 values as one block of the
/// reader row (<c>SHARPLIGHT_NORM_GROUPED_COPY</c>), and leaves out its f32 rows. Checked against the CPU, bit for bit against the
/// separate quantization (child runs with the switch on and off), and in the lowering (no <c>x→fp8</c> launch at prefill sizes).
/// </summary>
public sealed class GroupedNormCopyTests
{
    private const string OutVariable = "SL_TEST_GROUPED_COPY_OUT";
    private const int Heads = 6;
    private const int HeadDim = 128;
    private const int N = 256;

    private static (TG Tg, Value X, Value Z) Build()
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, Heads * HeadDim);
        var z = tg.InF("z", TG.T, Heads * HeadDim);
        var normed = b.RmsNorm(b.Reshape(x, 0, Heads, HeadDim), tg.RandW("nw", DataType.F32, 1f, HeadDim), 1e-6f);
        var gated = b.Mul(normed, b.Silu(b.Reshape(z, 0, Heads, HeadDim)));
        var w = tg.W("wo", DataType.F8E4M3_B128, new Shape(N, Heads * HeadDim), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * Heads * HeadDim, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)Heads * HeadDim), w));
        return (tg, x, z);
    }

    /// <summary>GPU against the CPU (the GEMM's E4M3 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(8)]
    [InlineData(40)]
    [InlineData(300)]
    public void GatedNormIntoFp8Projection(int t)
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        var (tg, x, z) = Build();
        var step = new Step(t, 0, (x, Rnd.F((long)t * Heads * HeadDim, 3)), (z, Rnd.F((long)t * Heads * HeadDim, 4)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512)[0];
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

    /// <summary>The norm-written E4M3 rows are the ones <c>quantize_fp8</c> writes from the f32 rows: the outputs are bit-identical with the switch on and off.</summary>
    [Fact]
    public void NormWrittenRowsMatchSeparateQuantization()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-grouped-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "norm"), ["SHARPLIGHT_NORM_GROUPED_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_NORM_GROUPED_COPY"] = "0" });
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

    /// <summary>The lowering (NVRTC only, no device): prefill steps quantize no x for the projection, decode-sized steps do.</summary>
    [Fact]
    public void PrefillStepsLaunchNoQuantization()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NormGroupedCopy && Sharplight.Shaders.DiagnosticSwitches.NormPrefillCopy, "SHARPLIGHT_NORM_GROUPED_COPY / norm prefill copies off");
        var translator = new NvrtcTranslator(89);
        var (tg, _, _) = Build();
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps,
                    DeviceFeatures.MatrixFp8, DeviceFeatures.Float8, DeviceFeatures.NativeGemmFp8 },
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

        Assert.DoesNotContain(Selected(300), n => n.Contains("x→fp8", StringComparison.Ordinal));
        Assert.DoesNotContain(Selected(40), n => n.Contains("x→fp8", StringComparison.Ordinal));
        Assert.Contains(Selected(8), n => n.Contains("x→", StringComparison.Ordinal));
    }

    private static void RunChild(Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(GroupedNormCopyTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(GroupedNormCopyTests).FullName}.{nameof(GatedNormIntoFp8Projection)}");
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
