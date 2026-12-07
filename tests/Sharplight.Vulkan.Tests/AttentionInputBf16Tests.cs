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
/// the steps before the first one of 65 rows or more stay bit-identical, that one changes. The BF16 cases (#1558): bf16 weights on the
/// hand-written f16 GEMM, which stores q / k / v as bf16 from its 65 rows on, and with q / k / v biases (Qwen2, gpt-oss) from the rows its
/// bias epilogue serves (1,024). The FP8 cases outside Reduced (#1914): Strict stores bf16 q / k / v as Reduced does, Full keeps f32.
/// The NVFP4 cases (#1963): the FP4 GEMM's q / k / v multi-output launch stores every member as bf16 from its first row (every step) under
/// every precision but Full (<c>SHARPLIGHT_FP4_OUT_BF16</c>).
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

    /// <summary>Step sizes of the BF16 cases: as <see cref="s_steps"/>, then a step the bias epilogue serves (1,100 rows).</summary>
    private static readonly int[] s_bf16Steps = [1, 40, 8, 64, 17, 65, 150, 1, 1100, 30];

    /// <summary>Index of the first step of the bias epilogue's rows (<see cref="s_bf16Steps"/>).</summary>
    private const int FirstBiasPrefill = 8;

    private const int Bf16Ctx = 2048;

    private static (TG Tg, Value H, Value Pos) Build(DataType? weights = null, bool bias = false)
    {
        var wt = weights ?? DataType.F8E4M3_B128;
        var tg = new TG();
        var b = tg.B;
        var t = TG.T;
        var h = tg.InF("h", t, Hidden);
        var pos = tg.In("pos", DataType.I32, t, 1);
        Value W(string name, int rows, int seed)
            => tg.W(name, wt, new Shape(rows, Hidden), Rnd.WeightBytes(wt, (long)rows * Hidden, seed, 0.05f));
        Value Project(string name, int rows, int seed)
        {
            var y = b.MatMul(h, W(name, rows, seed));
            return bias ? b.Add(y, tg.RandW(name + ".bias", DataType.F32, 0.5f, rows)) : y;
        }

        var qFull = b.Reshape(Project("wq", Hq * 2 * D, 71), 0, Hq, 2 * D);
        var q = b.RmsNorm(b.Slice(qFull, 2, 0, D), tg.RandW("qn", DataType.F32, 1f, D), 1e-6f);
        var gate = b.Slice(qFull, 2, D, D);
        var k = b.RmsNorm(b.Reshape(Project("wk", Hkv * D, 72), 0, Hkv, D), tg.RandW("kn", DataType.F32, 1f, D), 1e-6f);
        var v = b.Reshape(Project("wv", Hkv * D, 73), 0, Hkv, D);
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

    private static List<Step> Steps(Value h, Value pos, int[]? sizes = null)
    {
        var steps = new List<Step>();
        int past = 0;
        foreach (var (rows, i) in (sizes ?? s_steps).Select((r, i) => (r, i)))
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
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 256, ctx: Ctx), s_steps);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// BF16 weights (#1558; CUDA's hand-written f16 GEMM), with and without q / k / v biases, under Reduced against the CPU; a child run also
    /// writes the outputs to a file.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Bf16WeightsMatchCpu(bool bias)
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written f16 GEMM.");
        var (tg, h, pos) = Build(DataType.BF16, bias);
        var graph = tg.B.Build();
        var steps = Steps(h, pos, s_bf16Steps);
        var got = Diff.RunVulkan(graph, steps, maxTokens: Bf16Ctx, ctx: Bf16Ctx, allowReducedPrecision: true);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: Bf16Ctx, ctx: Bf16Ctx), s_bf16Steps);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{bias}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// FP8 weights outside Reduced (#1914): under Strict the hand-written FP8 GEMM stores q / k / v as bf16 from its 65 rows on too
    /// (<c>SHARPLIGHT_FP8_OUT_BF16</c>), under Full it does not. Against the CPU; a child run also writes the outputs to a file.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict)]
    [InlineData(MatrixPrecision.Full)]
    public void Fp8MatchesCpuOutsideReduced(MatrixPrecision precision)
    {
        RequireFp8Cuda();
        var (tg, h, pos) = Build();
        var graph = tg.B.Build();
        var steps = Steps(h, pos);
        var got = Diff.RunVulkan(graph, steps, maxTokens: 256, ctx: Ctx, precision: precision);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 256, ctx: Ctx), s_steps);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{precision}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// FP8 weights, <c>SHARPLIGHT_FP8_OUT_BF16</c> on and off (#1914): under Strict the steps before the first one of 65 rows or more are
    /// bit-identical and that one differs; under Full every step is bit-identical (q / k / v stay f32).
    /// </summary>
    [Fact]
    public void Fp8OutsideReducedOnlyPrefillStepsChange()
    {
        RequireFp8Cuda();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-fp8-out-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_FP8_OUT_BF16"] = "1" }, nameof(Fp8MatchesCpuOutsideReduced), 2);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_FP8_OUT_BF16"] = "0" }, nameof(Fp8MatchesCpuOutsideReduced), 2);
            byte[] Read(string name, MatrixPrecision precision, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{precision}.{step}"));
            for (int s = 0; s < s_steps.Length; s++)
            {
                Assert.Equal(Read("f32", MatrixPrecision.Full, s), Read("bf16", MatrixPrecision.Full, s));
                if (s < FirstPrefill)
                {
                    Assert.Equal(Read("f32", MatrixPrecision.Strict, s), Read("bf16", MatrixPrecision.Strict, s));
                }
                else if (s == FirstPrefill)
                {
                    Assert.NotEqual(Read("f32", MatrixPrecision.Strict, s), Read("bf16", MatrixPrecision.Strict, s));
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void RequireFp4Cuda()
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp4), "The device has no block-scaled FP4 matrices.");
    }

    /// <summary>
    /// NVFP4 weights (#1963): under Strict the FP4 GEMM's q / k / v launch stores bf16 rows from its first row on, under Full it does not.
    /// Against the CPU (E2M1 activations: a relative RMS error within 25 %; a misread plane gives garbage); a child run also writes the
    /// outputs to a file.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict)]
    [InlineData(MatrixPrecision.Full)]
    public void Fp4MatchesCpu(MatrixPrecision precision)
    {
        RequireFp4Cuda();
        var (tg, h, pos) = Build(DataType.NVFP4);
        var graph = tg.B.Build();
        var steps = Steps(h, pos);
        var got = Diff.RunVulkan(graph, steps, maxTokens: 256, ctx: Ctx, precision: precision);
        AssertClose(got, Diff.RunCpu(graph, steps, maxTokens: 256, ctx: Ctx), s_steps, 0.25);
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{precision}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// NVFP4 weights, <c>SHARPLIGHT_FP4_OUT_BF16</c> on and off (#1963): under Strict the first step (1 row) already differs (the bf16 store
    /// starts at the GEMM's first row), under Full every step is bit-identical (q / k / v stay f32).
    /// </summary>
    [Fact]
    public void Fp4StoresBf16FromTheFirstRow()
    {
        RequireFp4Cuda();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-fp4-out-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_FP4_OUT_BF16"] = "1" }, nameof(Fp4MatchesCpu), 2);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_FP4_OUT_BF16"] = "0" }, nameof(Fp4MatchesCpu), 2);
            byte[] Read(string name, MatrixPrecision precision, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{precision}.{step}"));
            for (int s = 0; s < s_steps.Length; s++)
            {
                Assert.Equal(Read("f32", MatrixPrecision.Full, s), Read("bf16", MatrixPrecision.Full, s));
            }

            Assert.NotEqual(Read("f32", MatrixPrecision.Strict, 0), Read("bf16", MatrixPrecision.Strict, 0));
            Assert.NotEqual(Read("f32", MatrixPrecision.Strict, FirstPrefill), Read("bf16", MatrixPrecision.Strict, FirstPrefill));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void AssertClose(IReadOnlyList<float[]> got, IReadOnlyList<float[]> want, int[] sizes, double tolerance = 0.1)
    {
        for (int s = 0; s < want.Count; s++)
        {
            double diff = 0, norm = 0;
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(float.IsFinite(got[s][i]), $"step {s}: [{i}] {got[s][i]}");
                diff += (double)(got[s][i] - want[s][i]) * (got[s][i] - want[s][i]);
                norm += (double)want[s][i] * want[s][i];
            }

            Assert.True(diff <= tolerance * tolerance * norm, $"step {s} ({sizes[s]} rows): relative RMS error {Math.Sqrt(diff / norm):F4}");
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
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_QKV_OUT_BF16"] = "1" }, nameof(MatchesCpu), 1);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_QKV_OUT_BF16"] = "0" }, nameof(MatchesCpu), 1);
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

    /// <summary>
    /// BF16 weights (#1558), switch on and off under Reduced: without biases the steps before the first one of 65 rows or more are
    /// bit-identical and that one differs; with biases the same holds for the first step of 1,024 rows or more (the bias epilogue's).
    /// </summary>
    [Fact]
    public void Bf16WeightsOnlyPrefillStepsChange()
    {
        Gpu.RequireCuda();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written f16 GEMM.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-qkv-out-bf16-w16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "bf16"), ["SHARPLIGHT_QKV_OUT_BF16"] = "1" }, nameof(Bf16WeightsMatchCpu), 2);
            RunChild(new() { [OutVariable] = Path.Combine(dir, "f32"), ["SHARPLIGHT_QKV_OUT_BF16"] = "0" }, nameof(Bf16WeightsMatchCpu), 2);
            byte[] Read(string name, bool bias, int step) => File.ReadAllBytes(Path.Combine(dir, $"{name}.{bias}.{step}"));
            foreach (var (bias, first) in new[] { (false, FirstPrefill), (true, FirstBiasPrefill) })
            {
                for (int s = 0; s <= first; s++)
                {
                    if (s < first)
                    {
                        Assert.Equal(Read("f32", bias, s), Read("bf16", bias, s));
                    }
                    else
                    {
                        Assert.NotEqual(Read("f32", bias, s), Read("bf16", bias, s));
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
            info.ArgumentList.Add(typeof(AttentionInputBf16Tests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(AttentionInputBf16Tests).FullName}.{method}");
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
