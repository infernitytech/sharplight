using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The fp8 in-projection of a gated DeltaNet mixer, read only by its causal conv1d (#1305), under <see cref="MatrixPrecision.Reduced"/>:
/// from the rows where the hand-written FP8 GEMM's tiles serve (65, above its decode form), the GEMM stores the conv input as bf16 and every
/// conv kernel loads it so (<c>SHARPLIGHT_CONV_IN_BF16</c>). Checked against the CPU (single sequence on both sides of the threshold, with
/// and without a second matmul of the same activations forming a multi-output group; multi-sequence steps) and in child runs with the
/// switch on and off: the steps before the first one of 65 rows or more stay bit-identical, that one changes. The BF16 cases (#1558): bf16
/// weights on the hand-written f16 GEMM (CUDA), which stores the conv input as bf16 from its 65 rows on too (also as a member of the
/// [qkv | z] multi-output form). The FP8 cases outside Reduced (#1914): Strict stores the bf16 conv input as Reduced does, Full keeps f32.
/// </summary>
public sealed class ConvInputBf16Tests
{
    private const string OutVariable = "SL_TEST_CONV_IN_BF16_OUT";
    private const int Hidden = 512;
    private const int Dk = 128;
    private const int Dv = 128;
    private const int Taps = 4;
    private const int N = 256;
    private const int Slots = 3;

    /// <summary>
    /// Step sizes of the single-sequence case: the skinny GEMM (1, 8), the decode form (64, 40, 17), then native tiles (65, 150, 300; the
    /// first step of those changes the carried states, so the later steps differ with the switch too).
    /// </summary>
    private static readonly int[] s_steps = [1, 40, 8, 64, 17, 65, 150, 1, 300];

    /// <summary>Index of the first step of the native tiles' rows.</summary>
    private const int FirstPrefill = 5;

    private static (TG Tg, Value[] Inputs) Build(int hv, bool qkv, DataType? weights = null)
    {
        var wt = weights ?? DataType.F8E4M3_B128;
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        int keyWidth = hv * Dk, channels = (2 * keyWidth) + (hv * Dv);
        var hi = tg.InF("h", t, Hidden);
        var g = tg.InF("g", t, hv);
        var beta = tg.InF("beta", t, hv);
        var wqkv = tg.W("wqkv", wt, new Shape(channels, Hidden), Rnd.WeightBytes(wt, (long)channels * Hidden, 71, 0.05f));
        var cs = tg.State("cs", DataType.F32, StateKind.Recurrent, Taps - 1, channels);
        var st = tg.State("st", DataType.F32, StateKind.Recurrent, hv, Dv, Dk);
        var mixed = b.Emit("CausalConv1d", [b.MatMul(hi, wqkv), tg.RandW("cw", DataType.F32, 1f, channels, Taps), cs], Attributes.From(("activation", "silu")),
            writes: [cs])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, hv, Dk), 1e-6f);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, hv, Dk), 1e-6f);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)hv * Dv), 0, hv, Dv);
        b.Output("y", b.Emit("GatedDeltaRule", [q, k, v, g, beta, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))), writes: [st])[0]);
        if (qkv)
        {
            // Another projection of h (the z gate): the two form a multi-output group.
            var wz = tg.W("wz", wt, new Shape(N, Hidden), Rnd.WeightBytes(wt, (long)N * Hidden, 81, 0.05f));
            b.Output("z", b.MatMul(hi, wz));
        }

        return (tg, [hi, g, beta]);
    }

    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int seed, int hv) =>
    [
        (inputs[0], Rnd.F((long)rows * Hidden, seed + 1)),
        (inputs[1], Rnd.F((long)rows * hv, seed + 2).Select(e => -Math.Abs(e) * 0.1f).ToArray()),
        (inputs[2], Rnd.F((long)rows * hv, seed + 3).Select(Math.Abs).ToArray()),
    ];

    private static void RequireFp8()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
    }

    /// <summary>
    /// Each step's outputs against the CPU's: the RMS of the difference within 10 % of the outputs' RMS (the E4M3 activations of the
    /// in-projection alone give 4-5 %; a misread layout gives garbage).
    /// </summary>
    private static void AssertClose(IReadOnlyList<float[]> got, IReadOnlyList<float[]> want, string what)
    {
        for (int s = 0; s < want.Count; s++)
        {
            double diff = 0, norm = 0;
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(float.IsFinite(got[s][i]), $"{what} step {s}: [{i}] {got[s][i]}");
                diff += (double)(got[s][i] - want[s][i]) * (got[s][i] - want[s][i]);
                norm += (double)want[s][i] * want[s][i];
            }

            Assert.True(diff <= 0.1 * 0.1 * norm, $"{what} step {s}: relative RMS error {Math.Sqrt(diff / norm):F4}");
        }
    }

    /// <summary>Single sequence against the CPU; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(2, false)]
    [InlineData(4, false)]
    [InlineData(4, true)]
    public void SingleSequenceMatchesCpu(int hv, bool qkv)
    {
        RequireFp8();
        var (tg, inputs) = Build(hv, qkv);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512, allowReducedPrecision: true);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), "single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{qkv}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// FP8 weights outside Reduced (#1914): under Strict the hand-written FP8 GEMM stores the conv input as bf16 from its 65 rows on too
    /// (<c>SHARPLIGHT_FP8_OUT_BF16</c>), under Full it does not. Single sequence against the CPU; a child run also writes the outputs.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict, false)]
    [InlineData(MatrixPrecision.Strict, true)]
    [InlineData(MatrixPrecision.Full, true)]
    public void Fp8SingleSequenceOutsideReducedMatchesCpu(MatrixPrecision precision, bool qkv)
    {
        RequireFp8();
        const int hv = 4;
        var (tg, inputs) = Build(hv, qkv);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512, precision: precision);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), $"fp8 {precision}");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{precision}.{qkv}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>BF16 weights (#1558): single sequence against the CPU under Reduced; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(2, false)]
    [InlineData(4, true)]
    public void Bf16WeightsSingleSequenceMatchesCpu(int hv, bool qkv)
    {
        Gpu.Require();
        var (tg, inputs) = Build(hv, qkv, DataType.BF16);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512, allowReducedPrecision: true);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), "bf16 single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{qkv}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>Multi-sequence steps (prefill-sized and decode-sized) against the CPU.</summary>
    [Theory]
    [InlineData(4, false)]
    [InlineData(4, true)]
    public void MultiSequenceMatchesCpu(int hv, bool qkv)
    {
        RequireFp8();
        AssertMultiSequenceMatchesCpu(hv, qkv, null);
    }

    /// <summary>BF16 weights (#1558) under Reduced: multi-sequence steps against the CPU.</summary>
    [Fact]
    public void Bf16WeightsMultiSequenceMatchesCpu()
    {
        Gpu.Require();
        AssertMultiSequenceMatchesCpu(4, true, DataType.BF16);
    }

    private static void AssertMultiSequenceMatchesCpu(int hv, bool qkv, DataType? weights)
    {
        var (tg, inputs) = Build(hv, qkv, weights);
        var g = MultiSequence.Transform(tg.B.Build(), Slots).Graph;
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

        AssertClose(Diff.RunVulkan(g, steps, maxTokens: 256, allowReducedPrecision: true), Diff.RunCpu(g, steps, maxTokens: 256), "multi");
    }

    /// <summary>
    /// With the switch on and off: the steps before the first one of 65 rows or more are bit-identical (f32 x), that one differs (the conv
    /// reads bf16 values), which shows the bf16 store is in use.
    /// </summary>
    [Fact]
    public void OnlyPrefillStepsChange()
    {
        RequireFp8();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmFp8), "The device has no hand-written FP8 GEMM.");
        AssertOnlyPrefillStepsChange(nameof(SingleSequenceMatchesCpu), ["2.False", "4.False", "4.True"]);
    }

    /// <summary>
    /// BF16 weights (#1558), switch on and off under Reduced: the steps before the first one of 65 rows or more are bit-identical, that one
    /// differs (the hand-written f16 GEMM stores the conv input as bf16 from its 65 rows on).
    /// </summary>
    [Fact]
    public void Bf16WeightsOnlyPrefillStepsChange()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written f16 GEMM.");
        AssertOnlyPrefillStepsChange(nameof(Bf16WeightsSingleSequenceMatchesCpu), ["2.False", "4.True"]);
    }

    /// <summary>
    /// FP8 weights, <c>SHARPLIGHT_FP8_OUT_BF16</c> on and off (#1914): under Strict the steps before the first one of 65 rows or more are
    /// bit-identical and that one differs; under Full every step is bit-identical (the conv input stays f32).
    /// </summary>
    [Fact]
    public void Fp8OutsideReducedOnlyPrefillStepsChange()
    {
        RequireFp8();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmFp8), "The device has no hand-written FP8 GEMM.");
        AssertOnlyPrefillStepsChange(nameof(Fp8SingleSequenceOutsideReducedMatchesCpu), ["Strict.False", "Strict.True"], "SHARPLIGHT_FP8_OUT_BF16",
            unchanged: ["Full.True"]);
    }

    private static void AssertOnlyPrefillStepsChange(string method, string[] configs, string toggle = "SHARPLIGHT_CONV_IN_BF16", string[]? unchanged = null)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sl-conv-in-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            int cases = configs.Length + (unchanged?.Length ?? 0);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), [toggle] = "1" }, method, cases);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), [toggle] = "0" }, method, cases);
            byte[] Read(string name, string config, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{config}.{step}"));
            foreach (string config in unchanged ?? [])
            {
                for (int s = 0; s < s_steps.Length; s++)
                {
                    Assert.Equal(Read("f32", config, s), Read("bf16", config, s));
                }
            }

            foreach (string config in configs)
            {
                for (int s = 0; s <= FirstPrefill; s++)
                {
                    if (s < FirstPrefill)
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
            info.ArgumentList.Add(typeof(ConvInputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(ConvInputBf16Tests).FullName}.{method}");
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
