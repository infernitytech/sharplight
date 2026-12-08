using System.Runtime.InteropServices;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A post-norm's residual sum <c>s = r + RmsNorm(h)</c> (one <c>RmsNorm+fused[Add]</c> launch) read by a 16-bit product and by other work
/// (#2349: a Gemma 4 layer's post-FFN sum, read by the per-layer-input gate [2560 → 256] and the next residual add): the norm writes the
/// GEMM's complete row-ranged f16 copy from its registers (row maximum, scaled values, scale word), so the product converts no x of its
/// own and no fixup follows. Checked against the CPU with residual rows beyond f16's range, bit for bit against the separate
/// <c>to_f16_ranged</c> conversion (child runs with <c>SHARPLIGHT_NORM_COMPLETE_RANGE</c> on and off), and in the lowering.
/// </summary>
public sealed class PostNormResidualHalfCopyTests
{
    private const string OutVariable = "SL_TEST_POST_NORM_HALF_COPY_OUT";
    private const int K = 1536;
    private const int N = 256;

    private static (TG Tg, Value R, Value H) Build(string fmt)
    {
        var tg = new TG();
        var b = tg.B;
        var r = tg.InF("r", TG.T, K);
        var h = tg.InF("h", TG.T, K);
        var sum = b.Add(b.RmsNorm(h, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f), r);
        b.Output("y", b.MatMul(sum, tg.RandW("wg", DataType.Get(fmt), 0.05f, N, K)));
        b.Output("s", b.Scale(sum, 0.5f));
        return (tg, r, h);
    }

    /// <summary>Residual rows with values up to 1.5e5 in every third row (sums beyond f16's 65504 and between 2^15 and it), when <paramref name="outliers"/>.</summary>
    private static float[] Residual(int t, bool outliers)
    {
        var rs = Rnd.F((long)t * K, 4);
        for (int row = 0; outliers && row < t; row += 3)
        {
            rs[((long)row * K) + 17] = 1.5e5f;
            rs[((long)row * K) + 700] = -4e4f;
        }

        return rs;
    }

    /// <summary>GPU against the CPU (the GEMM's f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("bf16", 1, true)]
    [InlineData("bf16", 8, true)]
    [InlineData("f16", 16, false)]
    [InlineData("bf16", 40, true)]
    [InlineData("f16", 64, true)]
    [InlineData("bf16", 300, true)]
    public void PostNormSumIntoHalfProduct(string fmt, int t, bool outliers)
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixF16), "The device has no f16 matrices.");
        var (tg, r, h) = Build(fmt);
        var step = new Step(t, 0, (r, Residual(t, outliers)), (h, Rnd.F((long)t * K, 3)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step], maxTokens: 512);
        var want = Diff.RunCpu(graph, [step], maxTokens: 512);
        for (int row = 0; row < t; row++)
        {
            // Per row: f16 rounding of the largest sums (up to ~1.5e5 times weights of 0.05) bounds the error.
            double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)want[0][(row * N) + c]));
            for (int c = 0; c < N; c++)
            {
                int i = (row * N) + c;
                Assert.True(float.IsFinite(got[0][i]) && Math.Abs(got[0][i] - want[0][i]) <= (0.02 * scale) + 0.05,
                    $"{fmt} T={t}: y[{row}, {c}] {got[0][i]} vs {want[0][i]} (largest output of the row {scale})");
            }
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{fmt}.{t}.{outliers}", MemoryMarshal.AsBytes(got[0].AsSpan()).ToArray());
        }
    }

    /// <summary>
    /// The norm-written copy is the one <c>to_f16_ranged</c> writes from the f32 rows (the same row maximum, the same scaled values and
    /// roundings), also in the rows the range scale shrinks: the outputs are bit-identical with the switch on and off.
    /// </summary>
    [Fact]
    public void NormWrittenCopyMatchesSeparateConversion()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixF16), "The device has no f16 matrices.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-post-norm-half-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "norm"), ["SHARPLIGHT_NORM_COMPLETE_RANGE"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_NORM_COMPLETE_RANGE"] = "0" });
            foreach (string name in new[] { "bf16.1.True", "bf16.8.True", "f16.16.False", "bf16.40.True", "f16.64.True", "bf16.300.True" })
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}")), File.ReadAllBytes(Path.Combine(dir, $"norm.{name}")));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device): from the skinny GEMM's rows on the product converts no x and no range fixup runs; the norm
    /// launch writes the copy (<c>rcm</c>, the register maximum, in its source).
    /// </summary>
    [Fact]
    public void ProductLaunchesNoConversion()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NormCompleteRangedCopy && Sharplight.Shaders.DiagnosticSwitches.NormHalfCopy
            && Sharplight.Shaders.DiagnosticSwitches.F16RangeGuard, "SHARPLIGHT_NORM_COMPLETE_RANGE / norm half copies / f16 range guard off");
        var program = Lower(Build("bf16").Tg.B.Build());
        if (program is null)
        {
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        foreach (int rows in new[] { 8, 16, 40, 64 })
        {
            var names = Selected(rows);
            Assert.Contains(names, n => n.StartsWith("RmsNorm+fused[Add]", StringComparison.Ordinal));
            Assert.DoesNotContain(names, n => n.Contains("x→ranged f16", StringComparison.Ordinal));
            Assert.DoesNotContain(names, n => n.Contains("f16 range", StringComparison.Ordinal));
        }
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
                Compile = new CompileOptions { MaxTokens = 512 },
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
        ChildTestRun.Run(typeof(PostNormResidualHalfCopyTests), nameof(PostNormSumIntoHalfProduct), environment, 6);
    }
}
