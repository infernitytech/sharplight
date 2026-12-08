using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Cached attention over an f16 cache into a K-quant o projection at decode steps (#2370): on CUDA the hand-written decode kernel
/// (<c>attn_decode_native.cu</c>, <c>O_H16</c>) and <c>decode_combine</c> (<c>DC_H16</c>) write the projection's plain f16 copy of the output,
/// so the projection's <c>to_f16_ranged</c> launch does not run at those steps; steps of that size that run flash attention instead convert
/// after the attention (<c>x→f16</c>). Checked against the CPU at short and long contexts (one key range and split rows), head sizes 128 and
/// 256 (the wide form), and bit for bit against the projection's own conversion (child runs with <c>SHARPLIGHT_ATTN_DECODE_F16_COPY</c> on and off).
/// </summary>
public sealed class DecodeAttentionHalfCopyTests
{
    private const string OutVariable = "SL_TEST_DECODE_ATTN_HALF_COPY_OUT";
    private const int Hq = 8;
    private const int N = 256;

    private static (ComputeGraph Graph, Value Q, Value K, Value V) Build(int d)
    {
        var tg = new TG();
        var b = tg.B;
        int hkv = 2;
        var qi = tg.InF("q", TG.T, Hq, d);
        var ki = tg.InF("k", TG.T, hkv, d);
        var vi = tg.InF("v", TG.T, hkv, d);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), hkv, d);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), hkv, d);
        b.CacheWrite(kc, ki);
        b.CacheWrite(vc, vi);
        var attn = b.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(d));
        long k = (long)Hq * d;
        b.Output("y", b.MatMul(b.Reshape(attn, 0, k), tg.RandW("wo", DataType.Q4_K, 0.05f, N, k)));
        return (b.Build(), qi, ki, vi);
    }

    /// <summary>A first step of <paramref name="first"/> rows (the context), then <paramref name="t"/> rows after them.</summary>
    private static Step[] Steps(Value q, Value k, Value v, int d, int first, int t)
    {
        int rows = first + t;
        var qs = Rnd.F((long)rows * Hq * d, 81);
        var ks = Rnd.F((long)rows * 2 * d, 82);
        var vs = Rnd.F((long)rows * 2 * d, 83);
        for (int i = 0; i < vs.Length; i++)
        {
            // Values up to ~3e4: outputs near f16's range limits stay in it (convex combinations).
            vs[i] *= i % 97 == 0 ? 30000f : 4f;
        }

        long q0 = (long)first * Hq * d, k0 = (long)first * 2 * d;
        return
        [
            new Step(first, 0, (q, qs[..(int)q0]), (k, ks[..(int)k0]), (v, vs[..(int)k0])),
            new Step(t, first, (q, qs[(int)q0..]), (k, ks[(int)k0..]), (v, vs[(int)k0..])),
        ];
    }

    private static readonly (int D, int First, int T)[] Cases = [(128, 40, 16), (128, 1500, 16), (128, 1500, 40), (128, 1500, 60), (256, 1500, 16), (256, 40, 5)];

    /// <summary>GPU against the CPU (the projection's f16 activations on the GPU only); a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData(128, 40, 16)]
    [InlineData(128, 1500, 16)]
    [InlineData(128, 1500, 40)]
    [InlineData(128, 1500, 60)]
    [InlineData(256, 1500, 16)]
    [InlineData(256, 40, 5)]
    public void DecodeRowsIntoOutputProjection(int d, int first, int t)
    {
        Gpu.Require();
        var (graph, q, k, v) = Build(d);
        var steps = Steps(q, k, v, d, first, t);
        (string Label, int Variants)[] launches = [];
        var gpu = Diff.RunVulkan(graph, steps, maxTokens: 2048, ctx: 2048,
            inspect: m => launches = [.. (m.Segments[0] as Sharplight.Cuda.CudaSegment)?.LaunchVariantCounts ?? []]);
        var cpu = Diff.RunCpu(graph, steps, maxTokens: 2048, ctx: 2048);
        for (int s = 0; s < steps.Length; s++)
        {
            int rows = (int)steps[s].T;
            for (int r = 0; r < rows; r++)
            {
                // Per row: the f16 rounding of the activations, the cache and the weights bounds the error.
                double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)cpu[s][(r * N) + c]));
                for (int c = 0; c < N; c++)
                {
                    int i = (r * N) + c;
                    Assert.True(float.IsFinite(gpu[s][i]) && Math.Abs(gpu[s][i] - cpu[s][i]) <= (0.02 * scale) + 1e-3,
                        $"D={d} first={first} T={t} step {s}: [{r}, {c}] {gpu[s][i]} vs {cpu[s][i]} (largest output of the row {scale})");
                }
            }
        }

        if (Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention) && Sharplight.Shaders.DiagnosticSwitches.AttentionDecodeHalfCopy
            && launches.Length > 0)
        {
            Assert.Contains(launches, l => l.Label.StartsWith("attention ", StringComparison.Ordinal) && l.Label.EndsWith(" →f16", StringComparison.Ordinal));
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            File.WriteAllBytes($"{path}.{d}.{first}.{t}", [.. gpu.SelectMany(o => MemoryMarshal.AsBytes(o.AsSpan()).ToArray())]);
        }
    }

    /// <summary>
    /// The attention-written copy is the projection's conversion of the f32 rows (the same f32 values rounded once to f16): the outputs are
    /// bit-identical with <c>SHARPLIGHT_ATTN_DECODE_F16_COPY</c> on and off.
    /// </summary>
    [Fact]
    public void AttentionWrittenCopyMatchesConversion()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeAttention), "The device has no native decode attention.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-decode-attn-half-copy-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "attention"), ["SHARPLIGHT_ATTN_DECODE_F16_COPY"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "conversion"), ["SHARPLIGHT_ATTN_DECODE_F16_COPY"] = "0" });
            foreach (var (d, first, t) in Cases)
            {
                string name = $"{d}.{first}.{t}";
                Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"conversion.{name}")), File.ReadAllBytes(Path.Combine(dir, $"attention.{name}")));
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static void RunChild(Dictionary<string, string> environment)
    {
        ChildTestRun.Run(typeof(DecodeAttentionHalfCopyTests), nameof(DecodeRowsIntoOutputProjection), environment, Cases.Length);
    }
}
