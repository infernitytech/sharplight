using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The f16 rows around the prompt attention on Metal tensor operations (#2426): an attention block as a decoder layer has it (q / k / v
/// projections of one x, q / k norms and ropes, cache writes into f16 caches, cached attention, o projection). At prompt steps of one
/// run of at least 64 rows <c>fm</c>'s register form stores the o projection's plain f16 input (<c>FMR_OH</c>,
/// <c>SHARPLIGHT_ATTN_FM_O_F16</c>) and reads f16 query words that the rope stored (<c>Q16</c> / <c>FMR_QH</c>,
/// <c>SHARPLIGHT_ATTN_FM_Q16</c>), and from 17 rows on the value projection's <c>gemm_sg</c> store or split-K reduction writes the cache's
/// f16 rows (<c>Y_HALF_RT</c>, <c>SHARPLIGHT_SG_CACHE_STORE</c>). Against the CPU at step sizes on every launch form, and bit for bit
/// against the three switches off: each store is the conversion the separate launch did (the o projection's rows below 2^15, where the
/// row-ranged conversion scales nothing). Other devices run the same graphs on their own launches.
/// </summary>
public sealed class PromptAttentionHalfRowsTests
{
    private const string OutVariable = "SL_TEST_PROMPT_ATTN_HALF_ROWS_OUT";
    private const int Hq = 8;
    private const int Hkv = 2;
    private const int N = 256;
    private const int Cases = 6;

    /// <summary>The shared part of the input rows that puts the value rows, and so the attention outputs, in the upper half of f16's range (up to 4.5e4).</summary>
    private const float CommonLarge = 80000f;

    /// <summary>Step sizes: the register form (300, 150, 64, 600), the threadgroup form and the split-K GEMMs (40, 17, 63), decode rows (1, 7, 12, 2).</summary>
    private static readonly int[] s_steps = [300, 1, 150, 7, 64, 40, 600, 12, 17, 63, 2, 200];

    private static (ComputeGraph Graph, Value X, Value Pos) Build(string format, int d, bool norm, string style, float valueScale)
    {
        var tg = new TG();
        var b = tg.B;
        int hidden = Hq * d;
        var type = DataType.Get(format);
        var x = tg.InF("x", TG.T, hidden);
        var pos = tg.In("pos", DataType.I32, TG.T, 1);
        var rope = Attributes.From(("dims", d), ("base", 10000f), ("style", style));
        var q = b.Reshape(b.MatMul(x, tg.RandW("wq", type, 0.03f, hidden, hidden)), 0, Hq, d);
        var k = b.Reshape(b.MatMul(x, tg.RandW("wk", type, 0.03f, Hkv * d, hidden)), 0, Hkv, d);
        var v = b.Reshape(b.MatMul(x, tg.RandW("wv", type, valueScale, Hkv * d, hidden)), 0, Hkv, d);
        q = b.Emit1("Rope", [norm ? b.RmsNorm(q, tg.RandW("qn", DataType.F32, 1f, d), 1e-6f) : q, pos], rope);
        k = b.Emit1("Rope", [norm ? b.RmsNorm(k, tg.RandW("kn", DataType.F32, 1f, d), 1e-6f) : k, pos], rope);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, d);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, d);
        b.CacheWrite(kc, k);
        b.CacheWrite(vc, v);
        var attention = b.CachedAttention(q, kc, vc, norm ? 1f / MathF.Sqrt(d) : 0.5f / MathF.Sqrt(d));
        b.Output("y", b.MatMul(b.Reshape(attention, 0, hidden), tg.RandW("wo", type, 0.05f, N, hidden)));
        return (b.Build(), x, pos);
    }

    /// <summary>
    /// The steps one after another. With <paramref name="largeEvery"/> every such input row is scaled past f16's range, so the
    /// projections read a row-ranged copy of x whose row scales the value projection's store undoes before it writes the cache.
    /// With <paramref name="common"/> every row holds that multiple of one vector beside its own values: the value rows then share a
    /// large part, which the attention's weighted means keep.
    /// </summary>
    private static List<Step> Steps(Value x, Value pos, int hidden, int largeEvery, float common)
    {
        var steps = new List<Step>();
        var shared = Rnd.F(hidden, 299);
        int past = 0;
        foreach (var (rows, i) in s_steps.Select((rows, i) => (rows, i)))
        {
            var xs = Rnd.F((long)rows * hidden, 300 + i);
            for (int r = 0; largeEvery > 0 && r < rows; r += largeEvery)
            {
                for (int c = 0; c < hidden; c++)
                {
                    xs[(r * hidden) + c] *= 90000f;
                }
            }

            for (int i2 = 0; common != 0 && i2 < xs.Length; i2++)
            {
                xs[i2] += common * shared[i2 % hidden];
            }

            steps.Add(new Step(rows, past, (x, xs), (pos, Enumerable.Range(past, rows).ToArray())));
            past += rows;
        }

        return steps;
    }

    /// <summary>
    /// The steps against the CPU, within the error of the f16 activations and caches; a child run also writes the outputs to a file.
    /// The last case's values reach the upper half of f16's range (attention outputs from 2^15 on stay plain f16 rows).
    /// The bound measures the f16 rows, so on CUDA (#2452, RTX 4090) the projections keep f16 activations: with
    /// <see cref="DeviceFeatures.NativeGemmInt8"/> the int8 GEMM reads q8_1 activations from 65 rows (llama.cpp's MMQ scheme; projections alone
    /// 3.7e-3 relative RMS instead of 3.5e-4). Through the softmax and the o projection over the attention outputs, that reached 4-9 % of a
    /// row's largest output in single elements. On GeForce cards (<see cref="DeviceFeatures.HalfRateF32Accumulation"/>) the large-value case
    /// also covers the prefill attention's f16 P · V chunks (<c>FN_PV16</c>): their sums overflow f16 above values of ~2,000, and the
    /// blocks that overflowed run their key loop again with scaled chunks (#2456; before, the outputs were NaN).
    /// </summary>
    [Theory]
    [InlineData("q4_k", 64, true, "neox", 0.03f, 0, 0f)]
    [InlineData("q8_0", 128, true, "neox", 0.03f, 0, 0f)]
    [InlineData("q6_k", 64, false, "gptj", 0.03f, 0, 0f)]
    [InlineData("f16", 32, true, "neox", 0.03f, 0, 0f)]
    [InlineData("q4_k", 64, true, "neox", 0.0002f, 3, 0f)]
    [InlineData("q8_0", 64, true, "neox", 0.03f, 0, CommonLarge)]
    public void MatchesCpu(string format, int d, bool norm, string style, float valueScale, int largeEvery, float common)
    {
        Gpu.Require();
        var (graph, x, pos) = Build(format, d, norm, style, valueScale);
        var steps = Steps(x, pos, Hq * d, largeEvery, common);
        int maxTokens = s_steps.Max();
        int ctx = s_steps.Sum() + 64;
        string[] labels = [];
        var disabled = new HashSet<string> { DeviceFeatures.NativeGemmInt8 };

        var got = Diff.RunVulkan(graph, steps, maxTokens: maxTokens, ctx: ctx, disabledFeatures: disabled,
            inspect: m => labels = [.. (m.Segments[0] as Sharplight.Metal.MetalSegment)?.LaunchLabels ?? []]);
        var want = Diff.RunCpu(graph, steps, maxTokens: maxTokens, ctx: ctx);
        for (int s = 0; s < want.Count; s++)
        {
            for (int r = 0; r < s_steps[s]; r++)
            {
                double scale = Enumerable.Range(0, N).Max(c => Math.Abs((double)want[s][(r * N) + c]));
                for (int c = 0; c < N; c++)
                {
                    int i = (r * N) + c;
                    Assert.True(float.IsFinite(got[s][i]) && Math.Abs(got[s][i] - want[s][i]) <= (0.03 * scale) + 1e-3,
                        $"{format} D {d} step {s} ({s_steps[s]} rows): [{r}, {c}] {got[s][i]} vs {want[s][i]} (largest output of the row {scale})");
                }
            }
        }

        var switches = (Output: Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashOutputHalf, Cache: Sharplight.Shaders.DiagnosticSwitches.SmallMatrixCacheStore);
        if (labels.Length > 0 && Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixTensorOps) && Sharplight.Shaders.DiagnosticSwitches.TensorOpsGemm
            && Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashRegisters && Sharplight.Shaders.DiagnosticSwitches.SmallMatrixEpilogue)
        {
            // The stores are planned (launches of their own) exactly while their switches are on.
            Assert.Equal(switches.Output, labels.Any(l => l.StartsWith("attention ", StringComparison.Ordinal) && l.EndsWith(" →f16", StringComparison.Ordinal)));
            // (f16 weights under strict precision take the split-f16 GEMM, which has no cache store.)
            Assert.Equal(switches.Cache && format != "f16",
                labels.Any(l => l.StartsWith("matmul ", StringComparison.Ordinal) && l.EndsWith(" →f16 cache", StringComparison.Ordinal)));
        }

        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{format}.{d}.{norm}.{largeEvery}.{(common != 0 ? "big" : "std")}.{s:D2}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>
    /// With the three switches on and off every step's outputs are the same bit for bit, but for the case whose attention outputs reach
    /// 2^15: there the separate conversion scales the row (a row-ranged copy) where the store writes it as it is, which the o projection's
    /// f16 products round differently in their last bits.
    /// </summary>
    [Fact]
    public void SwitchesChangeNoBit()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixTensorOps), "The device has no tensor-operation kernels.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-prompt-attn-half-rows-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            // The parent holds the machine-wide GPU lock for its children (tests/Shared/GpuLock.cs).
            foreach (var (name, value) in new[] { ("on", "1"), ("off", "0") })
            {
                ChildTestRun.Run(typeof(PromptAttentionHalfRowsTests), nameof(MatchesCpu), new Dictionary<string, string>
                {
                    [OutVariable] = Path.Combine(dir, name),
                    ["SHARPLIGHT_ATTN_FM_O_F16"] = value,
                    ["SHARPLIGHT_ATTN_FM_Q16"] = value,
                    ["SHARPLIGHT_SG_CACHE_STORE"] = value,
                    [Sharplight.Testing.GpuLock.Variable] = "held",
                }, Cases);
            }

            var on = Directory.GetFiles(dir, "on.*").Select(f => Path.GetFileName(f)).Order(StringComparer.Ordinal).ToList();
            Assert.Equal(Cases * s_steps.Length, on.Count);
            foreach (string name in on)
            {
                var a = File.ReadAllBytes(Path.Combine(dir, name));
                var b = File.ReadAllBytes(Path.Combine(dir, "off" + name[2..]));
                if (name.Contains(".big.", StringComparison.Ordinal))
                {
                    continue;
                }

                Assert.True(a.AsSpan().SequenceEqual(b), $"{name[3..]} differs");
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
