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
/// A per-head gated RmsNorm read through a reshape as one row of a 16-bit output projection (#1147, the gated DeltaNet layer's output in
/// bf16 / f16 checkpoints): from the prefill copy rows on, the norm writes the GEMM's f16 copy itself as a row-ranged copy (the gated
/// product norm · silu(z) is unbounded), flags the reader rows reaching 2^15 and leaves out its f32 rows; the fixup launch after it
/// rescales the flagged rows. Checked against the CPU with products beyond f16's range, bit for bit against the separate
/// <c>to_f16_ranged</c> conversion (child runs with <c>SHARPLIGHT_NORM_GROUPED_COPY</c> on and off), and in the lowering.
/// </summary>
public sealed class GroupedNormHalfCopyTests
{
    private const string OutVariable = "SL_TEST_GROUPED_HALF_COPY_OUT";
    private const int Heads = 6;
    private const int HeadDim = 128;
    private const int N = 256;

    private static (TG Tg, Value X, Value Z) Build(string fmt, int heads = Heads)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, heads * HeadDim);
        var z = tg.InF("z", TG.T, heads * HeadDim);
        var w = tg.RandW("wo", DataType.Get(fmt), 0.05f, N, heads * HeadDim);
        if (heads == 1)
        {
            // The norm's rows are the GEMM's rows: no reshape.
            var plain = b.Mul(b.RmsNorm(x, tg.RandW("nw", DataType.F32, 1f, HeadDim), 1e-6f), b.Silu(z));
            b.Output("y", b.MatMul(plain, w));
            return (tg, x, z);
        }

        var normed = b.RmsNorm(b.Reshape(x, 0, heads, HeadDim), tg.RandW("nw", DataType.F32, 1f, HeadDim), 1e-6f);
        var gated = b.Mul(normed, b.Silu(b.Reshape(z, 0, heads, HeadDim)));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)heads * HeadDim), w));
        return (tg, x, z);
    }

    /// <summary>z with values up to 1.5e5 in every third row (gated products beyond f16's 65504 and between 2^15 and it), when <paramref name="outliers"/>.</summary>
    private static float[] Gates(int t, bool outliers)
    {
        var zs = Rnd.F((long)t * Heads * HeadDim, 4);
        for (int r = 0; outliers && r < t; r += 3)
        {
            long row = (long)r * Heads * HeadDim;
            zs[row + 17] = 1.5e5f;
            zs[row + (2 * HeadDim) + 5] = 4e4f;
            zs[row + (5 * HeadDim) + 100] = 9e4f;
        }

        return zs;
    }

    /// <summary>GPU against the CPU (the GEMM's f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("bf16", 8, true)]
    [InlineData("bf16", 40, true)]
    [InlineData("f16", 40, false)]
    [InlineData("bf16", 300, true)]
    [InlineData("f16", 300, true)]
    [InlineData("bf16", 300, false)]
    public void GatedNormIntoHalfProjection(string fmt, int t, bool outliers)
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixF16), "The device has no f16 matrices.");
        var (tg, x, z) = Build(fmt);
        var step = new Step(t, 0, (x, Rnd.F((long)t * Heads * HeadDim, 3)), (z, Gates(t, outliers)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512)[0];
        var want = Diff.RunCpu(graph, [step], maxTokens: 512)[0];
        for (int r = 0; r < t; r++)
        {
            // Per row: f16 rounding of the largest products (up to ~1e5 times weights of 0.05) bounds the error.
            double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)want[(r * N) + c]));
            for (int c = 0; c < N; c++)
            {
                int i = (r * N) + c;
                Assert.True(float.IsFinite(got[i]) && Math.Abs(got[i] - want[i]) <= (0.02 * scale) + 0.05,
                    $"{fmt} T={t}: [{r}, {c}] {got[i]} vs {want[i]} (largest output of the row {scale})");
            }
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{fmt}.{t}.{outliers}", MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
        }
    }

    /// <summary>
    /// The norm-written copy is the one <c>to_f16_ranged</c> writes from the f32 rows: the outputs are bit-identical with the switch on
    /// and off where no row reaches 2^15. Flagged rows the fixup scales from the f16 values (the norm leaves out its f32 rows), which
    /// rounds twice where a scaled value is an f16 subnormal: those rows agree to a millionth of their largest output.
    /// </summary>
    [Fact]
    public void NormWrittenCopyMatchesSeparateConversion()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixF16), "The device has no f16 matrices.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-grouped-half-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "norm"), ["SHARPLIGHT_NORM_GROUPED_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_NORM_GROUPED_COPY"] = "0" });
            foreach (string name in new[] { "bf16.8.True", "f16.40.False", "bf16.300.False" })
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}")), File.ReadAllBytes(Path.Combine(dir, $"norm.{name}")));
            }

            foreach (string name in new[] { "bf16.40.True", "bf16.300.True", "f16.300.True" })
            {
                float[] separate = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}"))).ToArray();
                float[] norm = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(dir, $"norm.{name}"))).ToArray();
                Assert.Equal(separate.Length, norm.Length);
                for (int r = 0; r < separate.Length / N; r++)
                {
                    double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)separate[(r * N) + c]));
                    for (int c = 0; c < N; c++)
                    {
                        int i = (r * N) + c;
                        Assert.True(Math.Abs(norm[i] - separate[i]) <= 1e-6 * scale, $"{name}: [{r}, {c}] {norm[i]} vs {separate[i]}");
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
    /// The lowering (NVRTC only, no device): prefill steps convert no x for the projection (the norm writes the ranged copy and the fixup
    /// completes it), decode-sized steps convert it. With one head (norm rows as long as the GEMM's rows) the gated product's copy is
    /// ranged too, never a plain one.
    /// </summary>
    [Theory]
    [InlineData(Heads)]
    [InlineData(1)]
    public void PrefillStepsLaunchNoConversion(int heads)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NormGroupedCopy && Sharplight.Shaders.DiagnosticSwitches.NormPrefillCopy
            && Sharplight.Shaders.DiagnosticSwitches.F16RangeGuard, "SHARPLIGHT_NORM_GROUPED_COPY / norm prefill copies / f16 range guard off");
        var program = Lower(Build("bf16", heads).Tg.B.Build());
        if (program is null)
        {
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        foreach (int rows in new[] { 40, 300 })
        {
            Assert.DoesNotContain(Selected(rows), n => n.Contains("x→", StringComparison.Ordinal));
            Assert.Contains(Selected(rows), n => n.Contains("f16 range", StringComparison.Ordinal));
        }

        Assert.Contains(Selected(8), n => n.Contains("x→ranged f16", StringComparison.Ordinal));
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
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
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
            info.ArgumentList.Add(typeof(GroupedNormHalfCopyTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(GroupedNormHalfCopyTests).FullName}.{nameof(GatedNormIntoHalfProjection)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 6,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
