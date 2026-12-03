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
/// multi-sequence steps) and in child runs with the switch on and off: steps of up to 64 rows stay bit-identical, larger ones change.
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

    private static (TG Tg, Value[] Inputs) Build(int hv, bool qkv)
    {
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var hi = tg.InF("h", t, Hidden);
        var oi = tg.InF("o", t, hv, Dv);
        var wz = tg.W("wz", DataType.F8E4M3_B128, new Shape(hv * Dv, Hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)hv * Dv * Hidden, 71, 0.05f));
        var z = b.MatMul(hi, wz);
        var gated = b.Mul(b.RmsNorm(oi, tg.RandW("nw", DataType.F32, 1f, Dv), 1e-6f), b.Silu(b.Reshape(z, 0, hv, Dv)));
        var wo = tg.W("wo", DataType.F8E4M3_B128, new Shape(N, hv * Dv), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * hv * Dv, 61, 0.05f));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)hv * Dv), wo));
        if (qkv)
        {
            // Another projection of h (q / k / v): the two form a multi-output group.
            var wq = tg.W("wq", DataType.F8E4M3_B128, new Shape(3 * N, Hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, 3L * N * Hidden, 81, 0.05f));
            b.Output("q", b.MatMul(hi, wq));
        }

        return (tg, [hi, oi]);
    }

    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int seed, int hv) =>
    [
        (inputs[0], Rnd.F((long)rows * Hidden, seed + 1)),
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
    public void SingleSequenceMatchesCpu(int hv, bool qkv)
    {
        RequireFp8();
        var (tg, inputs) = Build(hv, qkv);
        var steps = s_steps.Select((rows, i) => new Step(rows, 0, Inputs(inputs, rows, 100 * i, hv))).ToList();
        var graph = tg.B.Build();
        var got = Diff.RunVulkan(graph, steps, maxTokens: 512);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 512), "single");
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
    [InlineData(16, false)]
    [InlineData(16, true)]
    public void MultiSequenceMatchesCpu(int hv, bool qkv)
    {
        RequireFp8();
        var (tg, inputs) = Build(hv, qkv);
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

        AssertClose(Diff.RunVulkan(g, steps, maxTokens: 256), Diff.RunCpu(g, steps, maxTokens: 256), "multi");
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
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_GEMM_OUT_BF16"] = "0" });
            byte[] Read(string name, string config, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{config}.{step}"));
            foreach (string config in new[] { "4.False", "16.False", "16.True" })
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

    private static void RunChild(Dictionary<string, string> environment)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(GemmOutputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(GemmOutputBf16Tests).FullName}.{nameof(SingleSequenceMatchesCpu)}");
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
