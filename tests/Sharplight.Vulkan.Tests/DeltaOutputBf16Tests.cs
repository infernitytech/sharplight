using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A gated delta rule whose output only the per-head gated RmsNorm reads, the norm writing the E4M3 rows of an fp8 output projection
/// (#1229, the gated DeltaNet layer): from the prefill copy rows on, every writer of the rule's output (the chunked state pass, and the
/// token-by-token kernel of short batches and short runs) stores it as bf16 and the norm loads it so (<c>SHARPLIGHT_DELTA_OUT_BF16</c>).
/// Checked against the CPU (single sequence: chunked and token-by-token steps on both sides of the threshold; multi-sequence steps with
/// long and short runs at once) and in child runs with the switch on and off: decode-sized steps stay bit-identical, prefill steps change.
/// The BF16 cases (#1558): a bf16 output projection, the norm writing its f16 copy, so the output is stored as bf16 only under
/// <see cref="MatrixPrecision.Reduced"/> with <c>SHARPLIGHT_DELTA_OUT_BF16=1</c> (opt-in; every provider: CUDA's state passes, state16.slang
/// on Vulkan / Metal): the child runs of <see cref="Bf16WeightsOnlyPrefillStepsChange"/> check them against the CPU with the switch on.
/// </summary>
public sealed class DeltaOutputBf16Tests
{
    private const string OutVariable = "SL_TEST_DELTA_OUT_BF16_OUT";
    private const int Dk = 128;
    private const int Dv = 128;
    private const int N = 256;
    private const int Slots = 3;

    /// <summary>Step sizes of the single-sequence case: chunked (150, 200), token by token above (40) and below (1, 8) the prefill copy rows.</summary>
    private static readonly int[] s_steps = [150, 1, 40, 8, 200];

    private static (TG Tg, Value[] Inputs) Build(int hk, int hv, DataType? weights = null)
    {
        var wt = weights ?? DataType.F8E4M3_B128;
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var qi = tg.InF("q", t, hk, Dk);
        var ki = tg.InF("k", t, hk, Dk);
        var vi = tg.InF("v", t, hv, Dv);
        var gi = tg.InF("g", t, hv);
        var bi = tg.InF("b", t, hv);
        var zi = tg.InF("z", t, hv * Dv);
        var st = tg.State("ssm", DataType.F32, StateKind.Recurrent, hv, Dv, Dk);
        var o = b.Emit("GatedDeltaRule", [b.L2Norm(qi, 1e-6f), b.L2Norm(ki, 1e-6f), vi, gi, bi, st], Attributes.From(("scale", 1f / MathF.Sqrt(Dk))),
            writes: [st])[0];
        var gated = b.Mul(b.RmsNorm(o, tg.RandW("nw", DataType.F32, 1f, Dv), 1e-6f), b.Silu(b.Reshape(zi, 0, hv, Dv)));
        var w = tg.W("wo", wt, new Shape(N, hv * Dv), Rnd.WeightBytes(wt, (long)N * hv * Dv, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)hv * Dv), w));
        return (tg, [qi, ki, vi, gi, bi, zi]);
    }

    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int seed, int hk, int hv) =>
    [
        (inputs[0], Rnd.F((long)rows * hk * Dk, seed + 1)),
        (inputs[1], Rnd.F((long)rows * hk * Dk, seed + 2)),
        (inputs[2], Rnd.F((long)rows * hv * Dv, seed + 3)),
        (inputs[3], Rnd.F((long)rows * hv, seed + 4).Select(x => -Math.Abs(x) * 0.1f).ToArray()),
        (inputs[4], Rnd.F((long)rows * hv, seed + 5).Select(Math.Abs).ToArray()),
        (inputs[5], Rnd.F((long)rows * hv * Dv, seed + 6)),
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

    /// <summary>
    /// Single sequence against the CPU; a child run also writes the outputs to a file. 16 key / 64 value heads take CUDA's row form of the
    /// state pass (delta_chunk_rows.cu), 2 / 4 its <c>delta_chunk_state</c>.
    /// </summary>
    [Theory]
    [InlineData(2, 4)]
    [InlineData(16, 64)]
    public void SingleSequenceMatchesCpu(int hk, int hv)
    {
        RequireFp8();
        var (tg, inputs) = Build(hk, hv);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hk, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 256);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 256), "single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>BF16 output projection (#1558) under Reduced: single sequence against the CPU; a child run also writes the outputs.</summary>
    [Theory]
    [InlineData(2, 4)]
    [InlineData(16, 64)]
    public void Bf16WeightsSingleSequenceMatchesCpu(int hk, int hv)
    {
        Gpu.Require();
        var (tg, inputs) = Build(hk, hv, DataType.BF16);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hk, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 256, precision: MatrixPrecision.Reduced);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 256), "bf16 single");
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{hv}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>Steps with long runs (chunked form) next to short ones (token by token, which then store bf16 too) against the CPU.</summary>
    [Theory]
    [InlineData(2, 4)]
    [InlineData(16, 64)]
    public void MultiSequenceMatchesCpu(int hk, int hv)
    {
        RequireFp8();
        AssertMultiSequenceMatchesCpu(hk, hv, null, MatrixPrecision.Strict);
    }

    /// <summary>BF16 output projection (#1558) under Reduced: multi-sequence steps against the CPU.</summary>
    [Fact]
    public void Bf16WeightsMultiSequenceMatchesCpu()
    {
        Gpu.Require();
        AssertMultiSequenceMatchesCpu(16, 64, DataType.BF16, MatrixPrecision.Reduced);
    }

    private static void AssertMultiSequenceMatchesCpu(int hk, int hv, DataType? weights, MatrixPrecision precision)
    {
        var (tg, inputs) = Build(hk, hv, weights);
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

            var data = Inputs(inputs, rows, 100 * si, hk, hv)
                .Select(x => (In(x.V.Name), x.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        AssertClose(Diff.RunVulkan(g, steps, maxTokens: 256, precision: precision), Diff.RunCpu(g, steps, maxTokens: 256), "multi");
    }

    /// <summary>
    /// With the switch on and off: the decode-sized steps (1 and 8 rows) are bit-identical (f32 output), the prefill steps differ (the norm
    /// reads bf16 values, so some E4M3 codes move), which shows the bf16 output is in use.
    /// </summary>
    [Fact]
    public void OnlyPrefillStepsChange()
    {
        RequireFp8();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        AssertOnlyPrefillStepsChange(nameof(SingleSequenceMatchesCpu));
    }

    /// <summary>
    /// BF16 output projection (#1558), switch on (opt-in) and off under Reduced: decode-sized steps bit-identical, prefill steps differ (the
    /// norm reads the bf16 output before writing the f16 copy); the multi-sequence steps with the switch on against the CPU.
    /// </summary>
    [Fact]
    public void Bf16WeightsOnlyPrefillStepsChange()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        AssertOnlyPrefillStepsChange(nameof(Bf16WeightsSingleSequenceMatchesCpu));
        RunChild(new() { ["SHARPLIGHT_DELTA_OUT_BF16"] = "1" }, nameof(Bf16WeightsMultiSequenceMatchesCpu), 1);
    }

    private static void AssertOnlyPrefillStepsChange(string method)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"sl-delta-out-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_DELTA_OUT_BF16"] = "1" }, method);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_DELTA_OUT_BF16"] = "0" }, method);
            byte[] Read(string name, int hv, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{hv}.{step}"));
            foreach (int hv in new[] { 4, 64 })
            {
                for (int s = 0; s < s_steps.Length; s++)
                {
                    if (s_steps[s] <= 8)
                    {
                        Assert.Equal(Read("f32", hv, s), Read("bf16", hv, s));
                    }
                    else
                    {
                        Assert.NotEqual(Read("f32", hv, s), Read("bf16", hv, s));
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void RunChild(Dictionary<string, string> environment, string method, int cases = 2)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(DeltaOutputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(DeltaOutputBf16Tests).FullName}.{method}");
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
