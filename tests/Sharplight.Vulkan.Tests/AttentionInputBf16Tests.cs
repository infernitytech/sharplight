using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A gated attention layer's fp8 q / k / v projections (Qwen3.5 / 3.8: the query rows interleave the output gate per head) on CUDA, under
/// <see cref="MatrixPrecision.Reduced"/> (#1373): from the rows where the hand-written FP8 GEMM's tiles serve (65, above its decode form),
/// the GEMMs store q / k / v as bf16, and the merged q / k norm + rope + cache write (<c>rope_qkv</c>) and the gate's Sigmoid · Mul load
/// them so (<c>SHARPLIGHT_QKV_OUT_BF16</c>). Checked against the CPU across the threshold, and in child runs with the switch on and off:
/// the steps before the first one of 65 rows or more stay bit-identical, that one changes.
/// </summary>
public sealed class AttentionInputBf16Tests
{
    private const string OutVariable = "SL_TEST_QKV_OUT_BF16_OUT";
    private const int Hidden = 512;
    private const int D = 128;
    private const int Hq = 4;
    private const int Hkv = 2;
    private const int Ctx = 512;

    /// <summary>Step sizes: the skinny GEMM (1, 8), the decode form (40, 64, 17), then native tiles (65, 150, 1, 30).</summary>
    private static readonly int[] s_steps = [1, 40, 8, 64, 17, 65, 150, 1, 30];

    /// <summary>Index of the first step of the native tiles' rows.</summary>
    private const int FirstPrefill = 5;

    private static (TG Tg, Value H, Value Pos) Build()
    {
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var h = tg.InF("h", t, Hidden);
        var pos = tg.In("pos", DataType.I32, t, 1);
        Value W(string name, int rows, int seed)
            => tg.W(name, DataType.F8E4M3_B128, new Shape(rows, Hidden), Rnd.WeightBytes(DataType.F8E4M3_B128, (long)rows * Hidden, seed, 0.05f));
        var qFull = b.Reshape(b.MatMul(h, W("wq", Hq * 2 * D, 71)), 0, Hq, 2 * D);
        var q = b.RmsNorm(b.Slice(qFull, 2, 0, D), tg.RandW("qn", DataType.F32, 1f, D), 1e-6f);
        var gate = b.Slice(qFull, 2, D, D);
        var k = b.RmsNorm(b.Reshape(b.MatMul(h, W("wk", Hkv * D, 72)), 0, Hkv, D), tg.RandW("kn", DataType.F32, 1f, D), 1e-6f);
        var v = b.Reshape(b.MatMul(h, W("wv", Hkv * D, 73)), 0, Hkv, D);
        var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
        q = b.Emit1("Rope", [q, pos], rope);
        k = b.Emit1("Rope", [k, pos], rope);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        b.CacheWrite(kc, k);
        b.CacheWrite(vc, v);
        var attn = b.CachedAttention(q, kc, vc, 1f / MathF.Sqrt(D));
        b.Output("o", b.Reshape(b.Mul(attn, b.Sigmoid(gate)), 0, Hq * D));
        return (tg, h, pos);
    }

    private static List<Step> Steps(Value h, Value pos)
    {
        var steps = new List<Step>();
        int past = 0;
        foreach (var (rows, i) in s_steps.Select((r, i) => (r, i)))
        {
            steps.Add(new Step(rows, past, (h, Rnd.F((long)rows * Hidden, 100 + i)), (pos, Enumerable.Range(past, rows).ToArray())));
            past += rows;
        }

        return steps;
    }

    private static void RequireFp8Cuda()
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmFp8), "The device has no hand-written FP8 GEMM.");
    }

    /// <summary>
    /// Each step's outputs against the CPU's: the RMS of the difference within 10 % of the outputs' RMS (the E4M3 activations of the
    /// projections give a few %; a misread plane gives garbage).
    /// </summary>
    [Fact]
    public void MatchesCpu()
    {
        RequireFp8Cuda();
        var (tg, h, pos) = Build();
        var graph = tg.B.Build();
        var steps = Steps(h, pos);
        var got = Diff.RunVulkan(graph, steps, maxTokens: 256, ctx: Ctx, allowReducedPrecision: true);
        var want = Diff.RunCpu(graph, steps, maxTokens: 256, ctx: Ctx);
        for (int s = 0; s < want.Count; s++)
        {
            double diff = 0, norm = 0;
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(float.IsFinite(got[s][i]), $"step {s}: [{i}] {got[s][i]}");
                diff += (double)(got[s][i] - want[s][i]) * (got[s][i] - want[s][i]);
                norm += (double)want[s][i] * want[s][i];
            }

            Assert.True(diff <= 0.1 * 0.1 * norm, $"step {s} ({s_steps[s]} rows): relative RMS error {Math.Sqrt(diff / norm):F4}");
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// With the switch on and off: the steps before the first one of 65 rows or more are bit-identical (f32 q / k / v), that one differs
    /// (the readers load bf16 values), which shows the bf16 planes are in use.
    /// </summary>
    [Fact]
    public void OnlyPrefillStepsChange()
    {
        RequireFp8Cuda();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-qkv-out-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_QKV_OUT_BF16"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_QKV_OUT_BF16"] = "0" });
            byte[] Read(string name, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{step}"));
            for (int s = 0; s <= FirstPrefill; s++)
            {
                if (s < FirstPrefill)
                {
                    Assert.Equal(Read("f32", s), Read("bf16", s));
                }
                else
                {
                    Assert.NotEqual(Read("f32", s), Read("bf16", s));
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
            info.ArgumentList.Add(typeof(AttentionInputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(AttentionInputBf16Tests).FullName}.{nameof(MatchesCpu)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 1,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
