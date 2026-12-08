using System.Runtime.InteropServices;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A gated FFN on K-quant weights at decode batches (#2056): the dual gate / up form of the hand-written K-quant decode GEMM
/// (<c>gemm_kq_native.cu</c>, CUDA) writes the down projection's row-ranged f16 copy of silu(g) · u in its store (<c>KQ_Y16</c>), flags
/// the rows reaching 2^15, and <c>f16_range_fixup</c> rescales them, instead of the down projection's <c>to_f16_ranged</c> launch.
/// Checked against the CPU with products beyond f16's range, bit for bit against the separate conversion (child runs with
/// <c>SHARPLIGHT_KQ_DUAL_F16_COPY</c> on and off: the fixup rescales the flagged rows from the f32 products, as the conversion does),
/// and in the lowering.
/// </summary>
public sealed class KQuantDualHalfCopyTests
{
    private const string OutVariable = "SL_TEST_KQ_DUAL_HALF_COPY_OUT";
    private const int K = 512;
    private const int Hidden = 1024;
    private const int N = 256;

    private static (TG Tg, Value X) Build(string fmt)
    {
        var tg = new TG();
        var b = tg.B;
        var type = DataType.Get(fmt);
        var x = tg.InF("x", TG.T, K);
        var gate = b.MatMul(x, tg.RandW("wg", type, 0.05f, Hidden, K));
        var up = b.MatMul(x, tg.RandW("wu", type, 0.05f, Hidden, K));
        b.Output("y", b.MatMul(b.Mul(b.Silu(gate), up), tg.RandW("wd", type, 0.05f, N, Hidden)));
        return (tg, x);
    }

    /// <summary>x with every third row scaled by 300 when <paramref name="outliers"/>: products of those rows reach 2^15 and f16's 65504.</summary>
    private static float[] Inputs(int t, bool outliers)
    {
        var xs = Rnd.F((long)t * K, 5);
        for (int r = 0; outliers && r < t; r += 3)
        {
            for (int c = 0; c < K; c++)
            {
                xs[((long)r * K) + c] *= 300f;
            }
        }

        return xs;
    }

    /// <summary>GPU against the CPU (the GEMMs' f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("q4_k", 16, false)]
    [InlineData("q4_k", 16, true)]
    [InlineData("q4_k", 40, true)]
    [InlineData("q6_k", 33, true)]
    [InlineData("q5_k", 64, false)]
    public void GatedFfnIntoDownProjection(string fmt, int t, bool outliers)
    {
        Gpu.Require();
        var (tg, x) = Build(fmt);
        var step = new Step(t, 0, (x, Inputs(t, outliers)));
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, [step])[0];
        var want = Diff.RunCpu(graph, [step])[0];
        bool flagged = false;
        for (int r = 0; r < t; r++)
        {
            // Per row: f16 rounding of the products (up to ~1e5 in the outlier rows) and of the dequantized weights bounds the error.
            double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)want[(r * N) + c]));
            flagged |= scale > 1e4;
            for (int c = 0; c < N; c++)
            {
                int i = (r * N) + c;
                Assert.True(float.IsFinite(got[i]) && Math.Abs(got[i] - want[i]) <= (0.02 * scale) + 0.05,
                    $"{fmt} T={t}: [{r}, {c}] {got[i]} vs {want[i]} (largest output of the row {scale})");
            }
        }

        Assert.Equal(outliers, flagged);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{fmt}.{t}.{outliers}", MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
        }
    }

    /// <summary>
    /// The copy the dual form writes is the one <c>to_f16_ranged</c> writes from the f32 products, flagged rows included: the outputs are
    /// bit-identical with the switch on and off.
    /// </summary>
    [Fact]
    public void DualWrittenCopyMatchesSeparateConversion()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmKQuant), "The device has no hand-written K-quant decode GEMM.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-kq-dual-half-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "dual"), ["SHARPLIGHT_KQ_DUAL_F16_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "separate"), ["SHARPLIGHT_KQ_DUAL_F16_COPY"] = "0" });
            foreach (string name in new[] { "q4_k.16.False", "q4_k.16.True", "q4_k.40.True", "q6_k.33.True", "q5_k.64.False" })
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate.{name}")), File.ReadAllBytes(Path.Combine(dir, $"dual.{name}")));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// The lowering (NVRTC only, no device): at decode batches of the dual form the down projection converts no x (the dual form writes the
    /// ranged copy and the fixup completes it); single-row steps (the int-dot matvecs) quantize x as before.
    /// </summary>
    [Fact]
    public void DecodeStepsLaunchNoConversion()
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.KQuantDualHalfCopy && Sharplight.Shaders.DiagnosticSwitches.F16RangeGuard,
            "SHARPLIGHT_KQ_DUAL_F16_COPY / f16 range guard off");
        var program = Lower(Build("q4_k").Tg.B.Build());
        if (program is null)
        {
            return;
        }

        List<string> Selected(int rows)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            return [.. program.Launches.Where(l => l.Select(b) is not null).Select(l => l.Name)];
        }

        foreach (int rows in new[] { 16, 40, 64 })
        {
            var selected = Selected(rows);
            Assert.Contains(selected, n => n.Contains("native kquant decode", StringComparison.Ordinal) && n.StartsWith("matmul2", StringComparison.Ordinal));
            Assert.DoesNotContain(selected, n => n.Contains("x→", StringComparison.Ordinal) && n.Contains($"[{Hidden}→{N}]", StringComparison.Ordinal));
            Assert.Contains(selected, n => n.Contains("f16 range", StringComparison.Ordinal));
        }

        Assert.DoesNotContain(Selected(1), n => n.Contains("f16 range", StringComparison.Ordinal));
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
                Features = new HashSet<string>
                {
                    DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.NativeGemmKQuant,
                    DeviceFeatures.IntDot,
                },
                MaxSharedMemory = 101376,
                ComputeUnits = 128,
                Compile = new CompileOptions { MaxTokens = 64 },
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
        ChildTestRun.Run(typeof(KQuantDualHalfCopyTests), nameof(GatedFfnIntoDownProjection), environment, 5);
    }
}
