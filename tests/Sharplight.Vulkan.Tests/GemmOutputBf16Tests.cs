using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A weight matmul whose output only the gated per-head RmsNorm reads through a reshape (the z gate of the gated DeltaNet layer), the norm
/// writing the E4M3 rows of an fp8 output projection (#1247): from the rows where the hand-written FP8 GEMM's tiles serve (65, above its
/// decode form), the GEMM stores z as bf16 and the norm's Silu loads it so (<c>SHARPLIGHT_GEMM_OUT_BF16</c>). Checked against the CPU (single
/// sequence on both sides of the threshold, with and without a second matmul of the same activations forming a multi-output group;
/// multi-sequence steps; a K for which Blackwell's tensor-copy tiles run stream-K, #1300) and in child runs with the switch on and off: steps of
/// up to 64 rows stay bit-identical, larger ones change. The BF16 cases (#1301): bf16 weights on the hand-written f16 GEMM (CUDA), the norm
/// writing the f16 copy of an f16 output projection, so z is stored as bf16 only under <see cref="MatrixPrecision.Reduced"/>; under
/// <see cref="MatrixPrecision.Strict"/> every step stays bit-identical.
/// </summary>
public sealed class GemmOutputBf16Tests
{
    private const string OutVariable = "SL_TEST_GEMM_OUT_BF16_OUT";
    private const int Hidden = 512;
    private const int Dv = 128;
    private const int N = 256;
    private const int Slots = 3;

    /// <summary>Step sizes of the single-sequence case: native tiles (150, 200, 65, 300), the decode form (64, 40, 17) and the skinny GEMM (1, 8).</summary>
    private static readonly int[] s_steps = [150, 1, 40, 8, 200, 64, 65, 17, 300];

    /// <summary>
    /// Step sizes of the stream-K case (K = <see cref="StreamKHidden"/>): on 82-188 SMs z's 128-row tensor-copy tiles (Blackwell) run stream-K
    /// at 300 rows (partial sums: fewer shared tiles than blocks) and 2,048 rows (the chain), between them a decode step.
    /// </summary>
    private static readonly int[] s_streamKSteps = [300, 1, 2048, 130];

    private const int StreamKHidden = 4096;

    private static (TG Tg, Value[] Inputs) Build(int hv, bool qkv, int hidden = Hidden, bool qkvFirst = false, DataType? weights = null)
    {
        var wt = weights ?? DataType.F8E4M3_B128;
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var hi = tg.InF("h", t, hidden);
        var oi = tg.InF("o", t, hv, Dv);
        // qkvFirst: both projections read the E4M3 rows a pre-norm writes, as in the layer.
        var x = qkv && qkvFirst ? b.RmsNorm(hi, tg.RandW("hw", DataType.F32, 1f, hidden), 1e-6f) : hi;
        Value? q = null;
        void Qkv(long width)
        {
            var wq = tg.W("wq", wt, new Shape(width, hidden), Rnd.WeightBytes(wt, width * hidden, 81, 0.05f));
            q = b.MatMul(x, wq);
            b.Output("q", q);
        }

        // Another projection of h (q / k / v) forms a multi-output group with z: z is its first member, or (qkvFirst, the gated DeltaNet
        // layer's order: q / k / v feed the delta rule whose output the norm reads) its second, the projection then feeding the norm's input.
        var normInput = oi;
        if (qkv && qkvFirst)
        {
            Qkv((long)hv * Dv);
            normInput = b.Add(oi, b.RmsNorm(b.Reshape(q!, 0, hv, Dv), tg.RandW("qw", DataType.F32, 1f, Dv), 1e-6f));
        }

        var wz = tg.W("wz", wt, new Shape(hv * Dv, hidden), Rnd.WeightBytes(wt, (long)hv * Dv * hidden, 71, 0.05f));
        var z = b.MatMul(x, wz);
        var gated = b.Mul(b.RmsNorm(normInput, tg.RandW("nw", DataType.F32, 1f, Dv), 1e-6f), b.Silu(b.Reshape(z, 0, hv, Dv)));
        var wo = tg.W("wo", wt, new Shape(N, hv * Dv), Rnd.WeightBytes(wt, (long)N * hv * Dv, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)hv * Dv), wo));
        if (qkv && !qkvFirst)
        {
            Qkv(3 * N);
        }

        return (tg, [hi, oi]);
    }

    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int seed, int hv, int hidden = Hidden) =>
    [
        (inputs[0], Rnd.F((long)rows * hidden, seed + 1)),
        (inputs[1], Rnd.F((long)rows * hv * Dv, seed + 2)),
    ];

    private static void RequireFp8()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
    }

    /// <summary>Each step's outputs against the CPU's, within the E4M3 activations' error (as GroupedNormCopyTests).</summary>
    private static void AssertClose(IReadOnlyList<float[]> got, IReadOnlyList<float[]> want, string what)
    {
        for (int s = 0; s < want.Count; s++)
        {
            double scale = want[s].Max(v => Math.Abs((double)v));
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(Math.Abs(got[s][i] - want[s][i]) <= 0.05 * scale, $"{what} step {s}: [{i}] {got[s][i]} vs {want[s][i]} (largest output {scale})");
            }
        }
    }

    /// <summary>Single sequence against the CPU; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(4, false)]
    [InlineData(16, false)]
    [InlineData(16, true)]
    [InlineData(16, true, true)]
    public void SingleSequenceMatchesCpu(int hv, bool qkv, bool qkvFirst = false)
    {
        RequireFp8();
        var (tg, inputs) = Build(hv, qkv, qkvFirst: qkvFirst);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), "single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{qkv}.{qkvFirst}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// A K large enough for the stream-K walk of the tensor-copy tiles (#1300: their fix-up stores bf16 too; single and multi-output forms)
    /// against the CPU. Elsewhere the same steps run on the other GEMM forms.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void StreamKStepsMatchCpu(bool qkv, bool qkvFirst)
    {
        RequireFp8();
        var (tg, inputs) = Build(16, qkv, StreamKHidden, qkvFirst);
        var steps = s_streamKSteps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, 16, StreamKHidden))).ToList();
        var graph = tg.B.Build();
        AssertClose(Diff.RunVulkan(graph, steps, maxTokens: 2048), Diff.RunCpu(graph, steps, maxTokens: 2048), "stream-k");
    }

    /// <summary>Multi-sequence steps (prefill-sized and decode-sized) against the CPU.</summary>
    [Theory]
    [InlineData(16, false)]
    [InlineData(16, true)]
    [InlineData(16, true, true)]
    public void MultiSequenceMatchesCpu(int hv, bool qkv, bool qkvFirst = false)
    {
        RequireFp8();
        var (tg, inputs) = Build(hv, qkv, qkvFirst: qkvFirst);
        var g = MultiSequence.Transform(tg.B.Build(), Slots).Graph;
        var steps = MultiSequenceSteps(g, inputs, hv);
        AssertClose(Diff.RunVulkan(g, steps, maxTokens: 256), Diff.RunCpu(g, steps, maxTokens: 256), "multi");
    }

    /// <summary>BF16 weights (#1301): single sequence against the CPU under Reduced (bf16 z) and Strict (f32 z); a child run also writes the outputs.</summary>
    [Theory]
    [InlineData(4, false, false, MatrixPrecision.Reduced)]
    [InlineData(16, false, false, MatrixPrecision.Reduced)]
    [InlineData(16, true, false, MatrixPrecision.Reduced)]
    [InlineData(16, true, true, MatrixPrecision.Reduced)]
    [InlineData(16, true, true, MatrixPrecision.Strict)]
    public void Bf16WeightsSingleSequenceMatchesCpu(int hv, bool qkv, bool qkvFirst, MatrixPrecision precision)
    {
        Gpu.Require();
        var (tg, inputs) = Build(hv, qkv, qkvFirst: qkvFirst, weights: DataType.BF16);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512, precision: precision);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), "bf16 single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{qkv}.{qkvFirst}.{precision}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>BF16 weights (#1301) under Reduced with a K for which the f16 GEMM's tiles run stream-K (and the multi-output form) against the CPU.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void Bf16WeightsStreamKStepsMatchCpu(bool qkv, bool qkvFirst)
    {
        Gpu.Require();
        var (tg, inputs) = Build(16, qkv, StreamKHidden, qkvFirst, DataType.BF16);
        var steps = s_streamKSteps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, 16, StreamKHidden))).ToList();
        var graph = tg.B.Build();
        AssertClose(Diff.RunVulkan(graph, steps, maxTokens: 2048, precision: MatrixPrecision.Reduced), Diff.RunCpu(graph, steps, maxTokens: 2048), "bf16 stream-k");
    }

    /// <summary>BF16 weights (#1301) under Reduced: multi-sequence steps against the CPU.</summary>
    [Fact]
    public void Bf16WeightsMultiSequenceMatchesCpu()
    {
        Gpu.Require();
        var (tg, inputs) = Build(16, true, qkvFirst: true, weights: DataType.BF16);
        var g = MultiSequence.Transform(tg.B.Build(), Slots).Graph;
        var steps = MultiSequenceSteps(g, inputs, 16);
        AssertClose(Diff.RunVulkan(g, steps, maxTokens: 256, precision: MatrixPrecision.Reduced), Diff.RunCpu(g, steps, maxTokens: 256), "bf16 multi");
    }

    /// <summary>
    /// BF16 weights (#1301), switch on and off: under Reduced steps of up to 64 rows are bit-identical and larger ones differ (the hand-written
    /// f16 GEMM stores z as bf16 from its 65 rows on); under Strict every step is bit-identical (no plan).
    /// </summary>
    [Fact]
    public void Bf16WeightsOnlyReducedPrefillStepsChange()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written f16 GEMM.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-gemm-out-bf16-w16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            string method = nameof(Bf16WeightsSingleSequenceMatchesCpu);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "1" }, method, 5);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "0" }, method, 5);
            byte[] Read(string name, string config, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{config}.{step}"));
            foreach (string config in new[] { "4.False.False.Reduced", "16.False.False.Reduced", "16.True.False.Reduced", "16.True.True.Reduced", "16.True.True.Strict" })
            {
                for (int s = 0; s < s_steps.Length; s++)
                {
                    if (s_steps[s] <= 64 || config.EndsWith("Strict", StringComparison.Ordinal))
                    {
                        Assert.Equal(Read("f32", config, s), Read("bf16", config, s));
                    }
                    else
                    {
                        Assert.NotEqual(Read("f32", config, s), Read("bf16", config, s));
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>The multi-sequence script's steps over graph <paramref name="g"/> (prefill-sized and decode-sized).</summary>
    private static List<Step> MultiSequenceSteps(ComputeGraph g, Value[] inputs, int hv)
    {
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 5) },
            new[] { (0, 1), (1, 1), (2, 130) },
            new[] { (0, 20), (1, 6), (2, 1) },
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        var length = new int[Slots];
        var steps = new List<Step>();
        foreach (var (step, si) in script.Select((x, i) => (x, i)))
        {
            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, n) = step[u];
                for (int i = 0; i < n; i++, r++)
                {
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = n;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - n;
                runs[u * 4 + 2] = n;
                runs[u * 4 + 3] = length[slot];
                length[slot] += n;
            }

            var data = Inputs(inputs, rows, 100 * si, hv)
                .Select(x => (In(x.V.Name), x.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        return steps;
    }

    /// <summary>
    /// With the switch on and off: steps of up to 64 rows are bit-identical (f32 z), the larger ones differ (the norm reads bf16 values, so
    /// some E4M3 codes move), which shows the bf16 store is in use.
    /// </summary>
    [Fact]
    public void OnlyPrefillStepsChange()
    {
        RequireFp8();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmFp8), "The device has no hand-written FP8 GEMM.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-gemm-out-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "1" }, nameof(SingleSequenceMatchesCpu), 4);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "0" }, nameof(SingleSequenceMatchesCpu), 4);
            byte[] Read(string name, string config, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{config}.{step}"));
            foreach (string config in new[] { "4.False.False", "16.False.False", "16.True.False", "16.True.True" })
            {
                for (int s = 0; s < s_steps.Length; s++)
                {
                    if (s_steps[s] <= 64)
                    {
                        Assert.Equal(Read("f32", config, s), Read("bf16", config, s));
                    }
                    else
                    {
                        Assert.NotEqual(Read("f32", config, s), Read("bf16", config, s));
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void RunChild(Dictionary<string, string> environment, string method, int cases)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(GemmOutputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(GemmOutputBf16Tests).FullName}.{method}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains($"Total: {cases},", output);
        Assert.Contains("Failed: 0,", output);
    }
}
