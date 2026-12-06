using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// A gated attention layer as Qwen3.5 / 3.8 build it (#1480): the query projection's rows interleave [q | gate] per head, the cached attention
/// reads the q half and its output is multiplied by sigmoid(gate) before the output projection reads it as rows of heads · D values. On CUDA the
/// prompt attention (<c>attn_prefill_native.cu</c>) computes the product in its epilogue (<c>FN_GATE</c>) and writes the product's f32 rows, or
/// the E4M3 rows of an fp8 projection (<c>FN_F8OUT</c>), and the <c>fused[Sigmoid,Mul]</c> launch runs only at the other steps. Checked against
/// the CPU, in the launches the steps select, and against the separate gate launch (child runs with <c>SHARPLIGHT_ATTN_GATE</c> on and off).
/// </summary>
public sealed class AttentionGateTests
{
    private const string OutVariable = "SL_TEST_ATTENTION_GATE_OUT";
    private const int Hq = 4;
    private const int Hkv = 2;
    private const int D = 256;
    private const int N = 256;
    private const int First = 64;

    private static (ComputeGraph Graph, Value Q, Value K, Value V) Build(string fmt, string cache)
    {
        var tg = new TG();
        var b = tg.B;
        var qi = tg.InF("q", TG.T, Hq, 2 * D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var cacheType = DataType.Get(cache);
        var kc = tg.State("kc", cacheType, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", cacheType, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        b.CacheWrite(kc, ki);
        b.CacheWrite(vc, vi);
        var attn = b.CachedAttention(b.Slice(qi, 2, 0, D), kc, vc, 1f / MathF.Sqrt(D));
        var gated = b.Mul(attn, b.Sigmoid(b.Slice(qi, 2, D, D)));
        var type = DataType.Get(fmt);
        long k = (long)Hq * D;
        var w = type == DataType.F8E4M3_B128
            ? tg.W("wo", type, new Shape(N, k), Rnd.WeightBytes(type, N * k, 61, 0.05f))
            : tg.RandW("wo", type, 0.05f, N, k);
        b.Output("y", b.MatMul(b.Reshape(gated, 0, k), w));
        return (b.Build(), qi, ki, vi);
    }

    /// <summary>A first step of <see cref="First"/> rows, then <paramref name="t"/> rows after them (the second reads the first's keys).</summary>
    private static Step[] Steps(Value q, Value k, Value v, int t)
    {
        int rows = First + t;
        var qs = Rnd.F((long)rows * Hq * 2 * D, 71);
        for (int i = 0; i < qs.Length; i++)
        {
            // Gates over a wide range: sigmoid near 0 and 1 as well.
            qs[i] *= 4f;
        }

        var ks = Rnd.F((long)rows * Hkv * D, 72);
        var vs = Rnd.F((long)rows * Hkv * D, 73);
        long q0 = (long)First * Hq * 2 * D, k0 = (long)First * Hkv * D;
        return
        [
            new Step(First, 0, (q, qs[..(int)q0]), (k, ks[..(int)k0]), (v, vs[..(int)k0])),
            new Step(t, First, (q, qs[(int)q0..]), (k, ks[(int)k0..]), (v, vs[(int)k0..])),
        ];
    }

    /// <summary>
    /// GPU against the CPU (the projection's E4M3 / f16 activations on the GPU only), and on CUDA with the native attention the launch that
    /// writes the product (<c>attention … ·gate</c> / <c>·gate →fp8</c>) at the prompt step; a child run also writes the outputs to a file.
    /// The f8e4m3_b32 cache with the fp8 projection is Qwen3.8-27B-NVFP4's case: until #1476 the source of that variant did not compile
    /// (<c>FN_F8OUT</c>'s row width and the f8 cache's code scale shared the macro name <c>FN_F8K</c>).
    /// </summary>
    [Theory]
    [InlineData("f8e4m3_b128", 8, "f16")]
    [InlineData("f8e4m3_b128", 300, "f16")]
    [InlineData("f8e4m3_b128", 300, "f8e4m3_b32")]
    [InlineData("bf16", 8, "f16")]
    [InlineData("bf16", 300, "f16")]
    [InlineData("f32", 300, "f16")]
    public void GatedAttentionOutput(string fmt, int t, string cache)
    {
        Gpu.Require();
        bool fp8 = fmt.StartsWith("f8", StringComparison.Ordinal);
        Assert.SkipUnless(!fp8 || Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8), "The device has no fp8 matrices.");
        var (graph, q, k, v) = Build(fmt, cache);
        var steps = Steps(q, k, v, t);
        (string Label, int Variants)[] launches = [];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: 512, ctx: 1024,
            inspect: m => launches = [.. (m.Segments[0] as Sharplight.Cuda.CudaSegment)?.LaunchVariantCounts ?? []]);
        var cpu = Diff.RunCpu(graph, steps, maxTokens: 512, ctx: 1024);
        for (int s = 0; s < steps.Length; s++)
        {
            int rows = (int)steps[s].T;
            for (int r = 0; r < rows; r++)
            {
                // Per row: the activations' rounding (E4M3: 3 mantissa bits per 128-value block; f16 / bf16) bounds the error.
                double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)cpu[s][(r * N) + c]));
                for (int c = 0; c < N; c++)
                {
                    int i = (r * N) + c;
                    Assert.True(float.IsFinite(gpu[s][i]) && Math.Abs(gpu[s][i] - cpu[s][i]) <= ((fp8 ? 0.1 : 0.02) * scale) + 1e-3,
                        $"{fmt} T={t} {cache} cache step {s}: [{r}, {c}] {gpu[s][i]} vs {cpu[s][i]} (largest output of the row {scale})");
                }
            }
        }

        if (Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention) && Sharplight.Shaders.DiagnosticSwitches.AttentionGate && launches.Length > 0
            && t > First)
        {
            // A 16-bit projection reads the row-ranged f16 copy the gate launch writes in its row form (#1148): the attention leaves the gate to it.
            bool gated = launches.Any(l => l.Label.StartsWith("attention ", StringComparison.Ordinal) && l.Label.Contains(" ·gate", StringComparison.Ordinal));
            if (fmt == "bf16")
            {
                Assert.False(gated, "the attention gates the output of a 16-bit projection");
            }
            else
            {
                string form = fp8 && Sharplight.Shaders.DiagnosticSwitches.AttentionGateFp8 ? " ·gate →fp8" : " ·gate";
                Assert.Contains(launches, l => l.Label.StartsWith("attention ", StringComparison.Ordinal) && l.Label.EndsWith(form, StringComparison.Ordinal));
            }
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes(cache == "f16" ? $"{path}.{fmt}.{t}" : $"{path}.{fmt}.{t}.{cache}", [.. gpu.SelectMany(o => MemoryMarshal.AsBytes(o.AsSpan()).ToArray())]);
        }
    }

    /// <summary>
    /// The attention-written product is the gate launch's: the outputs are bit-identical with <c>SHARPLIGHT_ATTN_GATE</c> on and off (the same
    /// f32 arithmetic, (o / l) · 1 / (1 + exp(−gate)), and E4M3 rows coded with quantize_fp8's arithmetic).
    /// </summary>
    [Fact]
    public void AttentionWrittenProductMatchesGateLaunch()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention), "The device has no native prompt attention.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-attention-gate-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "attention"), ["SHARPLIGHT_ATTN_GATE"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "launch"), ["SHARPLIGHT_ATTN_GATE"] = "0" });
            var names = new List<string> { "bf16.300", "f32.300" };
            if (Gpu.Device.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8))
            {
                names.Add("f8e4m3_b128.300");
                names.Add("f8e4m3_b128.300.f8e4m3_b32");
            }

            foreach (string name in names)
            {
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"launch.{name}")), File.ReadAllBytes(Path.Combine(dir, $"attention.{name}")));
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
            info.ArgumentList.Add(typeof(AttentionGateTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(AttentionGateTests).FullName}.{nameof(GatedAttentionOutput)}");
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
