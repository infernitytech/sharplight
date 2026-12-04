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
/// A gated attention layer's output gate attn · sigmoid(gate) over [T, heads, D], read through a reshape as one row of the output
/// projection (#1148, Qwen3.5 / 3.8 <c>attn_output_gate</c>): from the prefill copy rows on, the elementwise group takes the row form and
/// writes the GEMM's activations itself — the E4M3 rows of an fp8 projection, the row-ranged f16 copy of a 16-bit one (the product is
/// unbounded: flagged rows get the fixup launch) — and leaves out its f32 rows. Checked against the CPU, against the separate
/// quantization / conversion (child runs with <c>SHARPLIGHT_ELEMENTWISE_COPY</c> on and off), and in the lowering.
/// </summary>
public sealed class ElementwiseCopyTests
{
    private const string OutVariable = "SL_TEST_ELEMENTWISE_COPY_OUT";
    private const int Heads = 4;
    private const int HeadDim = 256;
    private const int N = 256;

    private static (TG Tg, Value X, Value G) Build(string fmt, int heads = Heads)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, heads * HeadDim);
        var g = tg.InF("g", TG.T, heads * HeadDim);
        var type = DataType.Get(fmt);
        long k = (long)heads * HeadDim;
        var w = type == DataType.F8E4M3_B128
            ? tg.W("wo", type, new Shape(N, k), Rnd.WeightBytes(type, N * k, 61, 0.05f))
            : tg.RandW("wo", type, 0.05f, N, k);
        if (heads == 1)
        {
            // The group's rows are the GEMM's rows: no reshape.
            b.Output("y", b.MatMul(b.Mul(x, b.Sigmoid(g)), w));
            return (tg, x, g);
        }

        var gated = b.Mul(b.Reshape(x, 0, heads, HeadDim), b.Sigmoid(b.Reshape(g, 0, heads, HeadDim)));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, k), w));
        return (tg, x, g);
    }

    /// <summary>x with values up to 1.5e5 in every third row (gated products beyond f16's 65504 and between 2^15 and it), when <paramref name="outliers"/>.</summary>
    private static float[] Attention(int t, bool outliers)
    {
        var xs = Rnd.F((long)t * Heads * HeadDim, 3);
        for (int r = 0; outliers && r < t; r += 3)
        {
            long row = (long)r * Heads * HeadDim;
            xs[row + 17] = 1.5e5f;
            xs[row + (2 * HeadDim) + 5] = 4e4f;
            xs[row + (3 * HeadDim) + 100] = -9e4f;
        }

        return xs;
    }

    /// <summary>GPU against the CPU (the GEMM's E4M3 / f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("f8e4m3_b128", 8, false)]
    [InlineData("f8e4m3_b128", 40, false)]
    [InlineData("f8e4m3_b128", 300, false)]
    [InlineData("bf16", 8, true)]
    [InlineData("bf16", 40, true)]
    [InlineData("f16", 40, false)]
    [InlineData("bf16", 300, true)]
    [InlineData("f16", 300, false)]
    public void GatedAttentionIntoProjection(string fmt, int t, bool outliers)
    {
        Gpu.Require();
        bool fp8 = fmt.StartsWith("f8", StringComparison.Ordinal);
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(fp8 ? DeviceFeatures.MatrixFp8 : DeviceFeatures.MatrixF16), "The device has no such matrices.");
        var (tg, x, g) = Build(fmt);
        var step = new Step(t, 0, (x, Attention(t, outliers)), (g, Rnd.F((long)t * Heads * HeadDim, 4)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512)[0];
        var want = Diff.RunCpu(graph, [step], maxTokens: 512)[0];
        for (int r = 0; r < t; r++)
        {
            // Per row: the activations' rounding (E4M3: 3 mantissa bits per 128-value block; f16 of products up to ~1e5) bounds the error.
            double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)want[(r * N) + c]));
            for (int c = 0; c < N; c++)
            {
                int i = (r * N) + c;
                Assert.True(float.IsFinite(got[i]) && Math.Abs(got[i] - want[i]) <= ((fp8 ? 0.1 : 0.02) * scale) + 0.05,
                    $"{fmt} T={t}: [{r}, {c}] {got[i]} vs {want[i]} (largest output of the row {scale})");
            }
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{fmt}.{t}.{outliers}", MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
        }
    }

    /// <summary>
    /// The group-written rows are the ones <c>quantize_fp8</c> / <c>to_f16_ranged</c> write from the f32 rows: the outputs are bit-identical
    /// with the switch on and off, except rows reaching 2^15, which the fixup scales from the f16 values (the group leaves out its f32 rows):
    /// those agree to a millionth of their largest output.
    /// </summary>
    [Fact]
    public void GroupWrittenRowsMatchSeparateConversion()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixF16), "The device has no f16 matrices.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-elementwise-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "group"), ["SHARPLIGHT_ELEMENTWISE_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_ELEMENTWISE_COPY"] = "0" });
            var names = new List<string> { "f16.40.False", "f16.300.False", "bf16.8.True" };
            if (Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8))
            {
                names.AddRange(["f8e4m3_b128.8.False", "f8e4m3_b128.40.False", "f8e4m3_b128.300.False"]);
            }

            foreach (string name in names)
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}")), File.ReadAllBytes(Path.Combine(dir, $"group.{name}")));
            }

            foreach (string name in new[] { "bf16.40.True", "bf16.300.True" })
            {
                float[] separate = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}"))).ToArray();
                float[] group = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, $"group.{name}"))).ToArray();
                Assert.Equal(separate.Length, group.Length);
                for (int r = 0; r < separate.Length / N; r++)
                {
                    double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)separate[(r * N) + c]));
                    for (int c = 0; c < N; c++)
                    {
                        int i = (r * N) + c;
                        Assert.True(Math.Abs(group[i] - separate[i]) <= 1e-6 * scale, $"{name}: [{r}, {c}] {group[i]} vs {separate[i]}");
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device): prefill steps convert / quantize no x for the projection (the gate's group writes it; the
    /// f16 copy's fixup completes flagged rows), decode-sized steps do. With one head (no reshape) as well.
    /// </summary>
    [Theory]
    [InlineData("bf16", Heads)]
    [InlineData("bf16", 1)]
    [InlineData("f8e4m3_b128", Heads)]
    [InlineData("f8e4m3_b128", 1)]
    public void PrefillStepsLaunchNoConversion(string fmt, int heads)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ElementwiseCopy && Sharplight.Shaders.DiagnosticSwitches.NormGroupedCopy && Sharplight.Shaders.DiagnosticSwitches.NormPrefillCopy
            && Sharplight.Shaders.DiagnosticSwitches.F16RangeGuard, "SHARPLIGHT_ELEMENTWISE_COPY / grouped / prefill copies / f16 range guard off");
        var program = Lower(Build(fmt, heads).Tg.B.Build());
        if (program is null)
        {
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        bool fp8 = fmt.StartsWith("f8", StringComparison.Ordinal);
        foreach (int rows in new[] { 40, 300 })
        {
            Assert.DoesNotContain(Selected(rows), n => n.Contains("x→", StringComparison.Ordinal));
            Assert.Contains(Selected(rows), n => n.Contains("fused[Sigmoid,Mul]", StringComparison.Ordinal));
            if (!fp8)
            {
                Assert.Contains(Selected(rows), n => n.Contains("f16 range", StringComparison.Ordinal));
            }
        }

        Assert.Contains(Selected(8), n => n.Contains("x→", StringComparison.Ordinal));
        Assert.DoesNotContain(Selected(8), n => n.Contains("f16 range", StringComparison.Ordinal));
    }

    private static KernelProgram? Lower(ComputeGraph graph)
    {
        var translator = new NvrtcTranslator(89);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        try
        {
            return GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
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
            return null;
        }
    }

    private static void RunChild(Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(ElementwiseCopyTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(ElementwiseCopyTests).FullName}.{nameof(GatedAttentionIntoProjection)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 8,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
