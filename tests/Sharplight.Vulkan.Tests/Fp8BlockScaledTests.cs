using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The block-scaled FP8 GEMM (<c>gemm_fp8_tma.cu</c> with <c>F8N_BLOCK_SCALED</c>, <see cref="DeviceFeatures.BlockScaledFp8"/> with <c>SHARPLIGHT_FP8_BLOCK_SCALED=1</c>)
/// against a CPU reference that models its E8M0 rounding: the weights requantized to power-of-two scales on the host
/// (<see cref="Fp8PowerOfTwoScales"/>, itself checked against a rounding reference that enumerates the E4M3 values) and activations
/// that power-of-two scales represent exactly. The GPU run gets the checkpoint's original weights, so its load-time requantization is
/// part of what is checked. The GPU tests run in a child process with the switch set (it is read once per process).
/// </summary>
public sealed class Fp8BlockScaledTests
{
    private const string Switch = "SHARPLIGHT_FP8_BLOCK_SCALED";

    /// <summary>Every finite non-negative E4M3 value, by code.</summary>
    private static readonly double[] s_values = [.. Enumerable.Range(0, 127).Select(c => (double)Fp8PowerOfTwoScales.Value((byte)c))];

    /// <summary>The nearest E4M3 value to <paramref name="v"/>, ties to the even code (the reference of the requantization).</summary>
    private static double Nearest(double v)
    {
        double a = Math.Abs(v), best = 0;
        int code = 0;
        for (int c = 0; c < s_values.Length; c++)
        {
            double d = Math.Abs(s_values[c] - a), e = Math.Abs(best - a);
            if (d < e || (d == e && c % 2 == 0 && code % 2 == 1))
            {
                best = s_values[c];
                code = c;
            }
        }

        return Math.CopySign(best, v);
    }

    /// <summary>
    /// The requantization of one block: the new scale is 2^ceil(log2(amax / 448)) and every new value the nearest E4M3 value (ties to even)
    /// of the old value over it; a second requantization changes no value.
    /// </summary>
    [Fact]
    public void RequantizationRoundsToNearestWithPowerOfTwoScales()
    {
        var rng = new Random(3);
        for (int trial = 0; trial < 400; trial++)
        {
            var codes = new byte[128];
            for (int i = 0; i < 128; i++)
            {
                int c = rng.Next(0, 127) | (rng.Next(2) << 7);
                codes[i] = (byte)(trial % 4 == 0 ? c & 0xBF : c);
            }

            float scale = trial % 7 == 0 ? MathF.ScaleB(1f, rng.Next(-12, 4)) : (float)(rng.NextDouble() * 0.01 + 1e-5);
            var before = codes.Select(c => (double)Fp8PowerOfTwoScales.Value(c) * scale).ToArray();
            float d = scale;
            Fp8PowerOfTwoScales.RequantizeBlock(codes, ref d);
            double amax = before.Max(Math.Abs);
            double expected = amax > 0 ? Math.Pow(2, Math.Ceiling(Math.Log2(amax / 448))) : 1;
            Assert.Equal(expected, d);
            for (int i = 0; i < 128; i++)
            {
                Assert.Equal(Nearest(before[i] / d) * d, (double)Fp8PowerOfTwoScales.Value(codes[i]) * d);
            }

            var after = codes.Select(c => (double)Fp8PowerOfTwoScales.Value(c) * d).ToArray();
            float d2 = d;
            Fp8PowerOfTwoScales.RequantizeBlock(codes, ref d2);
            for (int i = 0; i < 128; i++)
            {
                Assert.Equal(after[i], (double)Fp8PowerOfTwoScales.Value(codes[i]) * d2);
            }
        }
    }

    /// <summary>
    /// Raw f8e4m3_b128 rows ({ f32 d; u8 q[128] } blocks) of <paramref name="k"/> values requantized on the host as the load does: the
    /// reference's weights. Rows whose blocks share one normal scale stay as they are (#1339); the others are requantized block by block.
    /// </summary>
    private static byte[] Requantized(byte[] raw, int k)
    {
        var copy = (byte[])raw.Clone();
        int rowBytes = k / 128 * 132;
        for (int row = 0; row < copy.Length; row += rowBytes)
        {
            var scales = Enumerable.Range(0, k / 128).Select(b => BitConverter.ToSingle(copy, row + b * 132)).ToArray();
            if (Fp8PowerOfTwoScales.KeepsRow(scales, k / 128, 1, 0))
            {
                continue;
            }

            for (int at = row; at < row + rowBytes; at += 132)
            {
                float d = BitConverter.ToSingle(copy, at);
                Fp8PowerOfTwoScales.RequantizeBlock(copy.AsSpan(at + 4, 128), ref d);
                BitConverter.TryWriteBytes(copy.AsSpan(at, 4), d);
            }
        }

        return copy;
    }

    /// <summary>
    /// <paramref name="raw"/> f8e4m3_b128 rows of <paramref name="k"/> values with one scale per row (a per-channel checkpoint; not a
    /// power of two), except every third row, which keeps its differing block scales: both kinds of rows in one weight.
    /// </summary>
    private static byte[] PerChannel(byte[] raw, int k, int seed)
    {
        var rng = new Random(seed);
        int rowBytes = k / 128 * 132;
        for (int row = 0; row * rowBytes < raw.Length; row++)
        {
            if (row % 3 == 0)
            {
                continue;
            }

            float s = (float)(rng.NextDouble() * 3e-4 + 1e-5);
            for (int b = 0; b < k / 128; b++)
            {
                BitConverter.TryWriteBytes(raw.AsSpan(row * rowBytes + b * 132, 4), s);
            }
        }

        return raw;
    }

    /// <summary>
    /// A grouped unit's rows whose blocks share one normal scale keep their codes and scale; the others are requantized to power-of-two
    /// scales. The epilogue factor (<see cref="Fp8PowerOfTwoScales.Residual"/>) times the scale's exponent field is the scale.
    /// </summary>
    [Fact]
    public void RowsWithOneScaleKeepTheirCodes()
    {
        const int Rows = 128, Blocks = 4;
        var rng = new Random(9);
        var unit = new byte[Rows * Blocks * 132];
        for (int i = 0; i < Rows * Blocks * 128; i++)
        {
            unit[i] = (byte)(rng.Next(0, 127) | (rng.Next(2) << 7));
        }

        var scales = MemoryMarshal.Cast<byte, float>(unit.AsSpan(Rows * Blocks * 128));
        for (int row = 0; row < Rows; row++)
        {
            float s = (float)(rng.NextDouble() * 0.01 + 1e-5);
            for (int b = 0; b < Blocks; b++)
            {
                // Rows 0 mod 4: differing scales; 1 mod 4: a zero scale (requantized); the others one scale (2 mod 4 a power of two).
                scales[b * Rows + row] = (row % 4) switch
                {
                    0 => s * (b + 1),
                    1 => 0f,
                    2 => MathF.ScaleB(1f, -9),
                    _ => s,
                };
            }
        }

        var before = (byte[])unit.Clone();
        Fp8PowerOfTwoScales.Requantize(unit, Blocks, Rows);
        var after = MemoryMarshal.Cast<byte, float>(unit.AsSpan(Rows * Blocks * 128));
        for (int row = 0; row < Rows; row++)
        {
            bool kept = row % 4 >= 2;
            if (kept)
            {
                Assert.True(before.AsSpan(row * Blocks * 128, Blocks * 128).SequenceEqual(unit.AsSpan(row * Blocks * 128, Blocks * 128)), $"row {row}");
            }

            for (int b = 0; b < Blocks; b++)
            {
                float d = after[b * Rows + row];
                if (kept)
                {
                    Assert.Equal(MemoryMarshal.Cast<byte, float>(before.AsSpan(Rows * Blocks * 128))[b * Rows + row], d);
                    float p = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(d) & 0x7F800000u);
                    Assert.Equal(d, p * Fp8PowerOfTwoScales.Residual(d));
                }
                else
                {
                    Assert.Equal(1f, Fp8PowerOfTwoScales.Residual(d));
                }
            }
        }
    }

    /// <summary>True when this process runs the block-scaled GEMM (child runs on a device with the feature).</summary>
    private static bool Active()
    {
        Gpu.Require();
        return Environment.GetEnvironmentVariable(Switch) == "1" && Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8);
    }

    private static void Compare(string op, Func<bool, (TG Graph, Value X)> build, int t, int k, int seed, string what)
    {
        var x = Rnd.ExactFp8((long)t * k, seed);
        var gpu = build(false);
        var cpu = build(true);
        var got = Diff.RunVulkan(gpu.Graph.B.Build(), [new Step(t, 0, (gpu.X, x))], maxTokens: t)[0];
        var want = Diff.RunCpu(cpu.Graph.B.Build(), [new Step(t, 0, (cpu.X, x))], maxTokens: t)[0];
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < got.Length; i++)
        {
            double err = Math.Abs(got[i] - want[i]) - (2e-3 + 1e-3 * Math.Abs(want[i]));
            Assert.True(err <= 0, $"{op} {what}: [{i}] {got[i]} vs {want[i]}");
        }
    }

    /// <summary>Single matmuls in the 128-row tiles (and the 64-row tiles of the same plan) against the E8M0 reference.</summary>
    [Theory]
    [InlineData(256, 256, 1024)]
    [InlineData(640, 384, 2048)]
    [InlineData(1000, 512, 512)]
    public void MatMulMatchesE8m0Reference(int t, int n, int k)
    {
        if (!Active())
        {
            return;
        }

        var raw = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)n * k, 21, 0.05f);
        (TG, Value) Build(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, k);
            var w = tg.W("w", DataType.F8E4M3_B128, new Shape(n, k), reference ? Requantized(raw, k) : raw);
            tg.B.Output("y", tg.B.MatMul(x, w));
            return (tg, x);
        }

        Compare("MatMul.fp8.bs", Build, t, k, 5, $"T={t} N={n} K={k}");
    }

    /// <summary>The dual gate / up pair with SiLU · mul in the store, against the E8M0 reference.</summary>
    [Theory]
    [InlineData(300)]
    [InlineData(1024)]
    public void DualMatchesE8m0Reference(int t)
    {
        if (!Active())
        {
            return;
        }

        const int K = 1024, N = 384;
        var rg = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 31, 0.05f);
        var ru = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 32, 0.05f);
        (TG, Value) Build(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            var g = tg.B.MatMul(x, tg.W("wg", DataType.F8E4M3_B128, new Shape(N, K), reference ? Requantized(rg, K) : rg));
            var u = tg.B.MatMul(x, tg.W("wu", DataType.F8E4M3_B128, new Shape(N, K), reference ? Requantized(ru, K) : ru));
            tg.B.Output("y", tg.B.Mul(tg.B.Silu(g), u));
            return (tg, x);
        }

        Compare("MatMul2.fp8.bs", Build, t, K, 11, $"T={t} N={N} K={K}");
    }

    /// <summary>
    /// Per-channel weights (#1339): rows with one non-power-of-two scale keep their codes, the GEMM applies the scale's mantissa in its
    /// epilogue, so the reference is the checkpoint itself on those rows (single, dual and q / k / v multi-output forms; batches with
    /// partial tiles and stream-K tails).
    /// </summary>
    [Theory]
    [InlineData(300)]
    [InlineData(2048)]
    public void PerChannelWeightsMatchTheCheckpoint(int t)
    {
        if (!Active())
        {
            return;
        }

        const int K = 1024, N = 384;
        var w1 = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)1024 * K, 51, 0.05f), K, 1);
        (TG, Value) Single(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            tg.B.Output("y", tg.B.MatMul(x, tg.W("w", DataType.F8E4M3_B128, new Shape(1024, K), reference ? Requantized(w1, K) : w1)));
            return (tg, x);
        }

        Compare("MatMul.fp8.bs.channel", Single, t, K, 7, $"T={t}");

        var rg = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 52, 0.05f), K, 2);
        var ru = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 53, 0.05f), K, 3);
        (TG, Value) Dual(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            var g = tg.B.MatMul(x, tg.W("wg", DataType.F8E4M3_B128, new Shape(N, K), reference ? Requantized(rg, K) : rg));
            var u = tg.B.MatMul(x, tg.W("wu", DataType.F8E4M3_B128, new Shape(N, K), reference ? Requantized(ru, K) : ru));
            tg.B.Output("y", tg.B.Mul(tg.B.Silu(g), u));
            return (tg, x);
        }

        Compare("MatMul2.fp8.bs.channel", Dual, t, K, 8, $"T={t}");

        var wq = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)512 * K, 54, 0.05f), K, 4);
        var wk = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)256 * K, 55, 0.05f), K, 5);
        var wv = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)256 * K, 56, 0.05f), K, 6);
        (TG, Value) Multi(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            Value M(string name, byte[] raw, int rows) => tg.B.MatMul(x, tg.W(name, DataType.F8E4M3_B128, new Shape(rows, K), reference ? Requantized(raw, K) : raw));
            tg.B.Output("q", M("wq", wq, 512));
            tg.B.Output("k", M("wk", wk, 256));
            tg.B.Output("v", M("wv", wv, 256));
            return (tg, x);
        }

        Compare("MatMul3.fp8.bs.channel", Multi, t, K, 9, $"T={t}");

        // Gate / up into the down projection: the dual pair's E4M3 store (QOUT) takes its maxima after the factors.
        var wd = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)K * 512, 57, 0.05f), 512, 7);
        var mg = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)512 * K, 58, 0.05f), K, 8);
        var mu = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, (long)512 * K, 59, 0.05f), K, 9);
        (TG, Value) Mlp(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            var g = tg.B.MatMul(x, tg.W("wg", DataType.F8E4M3_B128, new Shape(512, K), reference ? Requantized(mg, K) : mg));
            var u = tg.B.MatMul(x, tg.W("wu", DataType.F8E4M3_B128, new Shape(512, K), reference ? Requantized(mu, K) : mu));
            var h = tg.B.Mul(tg.B.Silu(g), u);
            tg.B.Output("y", tg.B.MatMul(h, tg.W("wd", DataType.F8E4M3_B128, new Shape(K, 512), reference ? Requantized(wd, 512) : wd)));
            return (tg, x);
        }

        var xm = Rnd.ExactFp8((long)t * K, 10);
        var gpu = Mlp(false);
        var cpu = Mlp(true);
        var got = Diff.RunVulkan(gpu.Item1.B.Build(), [new Step(t, 0, (gpu.Item2, xm))], maxTokens: t)[0];
        var want = Diff.RunCpu(cpu.Item1.B.Build(), [new Step(t, 0, (cpu.Item2, xm))], maxTokens: t)[0];
        double largest = want.Max(v => Math.Abs((double)v)), sum = 0;
        for (int i = 0; i < got.Length; i++)
        {
            // The down input is E4M3-rounded on the GPU only (up to 2^-4 of each value), so compare the relative RMS error.
            sum += (got[i] - want[i]) * (double)(got[i] - want[i]);
        }

        double rms = Math.Sqrt(sum / got.Length), wantRms = Math.Sqrt(want.Sum(v => (double)v * v) / want.Length);
        Assert.True(rms <= 0.05 * wantRms, $"MLP.fp8.bs.channel T={t}: RMS error {rms} vs output RMS {wantRms} (largest {largest})");
    }

    /// <summary>
    /// Child run of <see cref="E4m3StoreMatchesSeparateQuantization"/>: a gate / up pair (SiLU · mul) feeding a down projection, its output
    /// written to the file <c>SL_TEST_FP8_OUT</c> names; checked against the E8M0 reference to the E4M3 rounding of the down input.
    /// </summary>
    [Theory]
    [InlineData(300)]
    [InlineData(1024)]
    public void MlpOutput(int t)
    {
        Gpu.Require();
        if (Environment.GetEnvironmentVariable("SL_TEST_FP8_OUT") is not { } path)
        {
            return;
        }

        // The reference models the E8M0 rounding of the weights only where the block-scaled mode runs.
        bool blockScaled = Active();

        const int K = 1024, N = 512;
        var rg = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 41, 0.05f);
        var ru = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)N * K, 42, 0.05f);
        var rd = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)K * N, 43, 0.05f);
        (TG, Value) Build(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            byte[] W(byte[] raw, int k) => reference && blockScaled ? Requantized(raw, k) : raw;
            var g = tg.B.MatMul(x, tg.W("wg", DataType.F8E4M3_B128, new Shape(N, K), W(rg, K)));
            var u = tg.B.MatMul(x, tg.W("wu", DataType.F8E4M3_B128, new Shape(N, K), W(ru, K)));
            var h = tg.B.Mul(tg.B.Silu(g), u);
            tg.B.Output("y", tg.B.MatMul(h, tg.W("wd", DataType.F8E4M3_B128, new Shape(K, N), W(rd, N))));
            return (tg, x);
        }

        var x = Rnd.ExactFp8((long)t * K, 13);
        var gpu = Build(false);
        var cpu = Build(true);
        var got = Diff.RunVulkan(gpu.Item1.B.Build(), [new Step(t, 0, (gpu.Item2, x))], maxTokens: t)[0];
        var want = Diff.RunCpu(cpu.Item1.B.Build(), [new Step(t, 0, (cpu.Item2, x))], maxTokens: t)[0];
        double scale = want.Max(v => Math.Abs((double)v));
        for (int i = 0; i < got.Length; i++)
        {
            // The down input is E4M3-rounded on the GPU only (up to 2^-4 of each value).
            Assert.True(Math.Abs(got[i] - want[i]) <= 0.1 * scale, $"MLP T={t}: [{i}] {got[i]} vs {want[i]} (largest output {scale})");
        }

        File.WriteAllBytes($"{path}.{t}", MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
    }

    /// <summary>
    /// The dual GEMM's E4M3 store (<c>QOUT</c>, from <c>SHARPLIGHT_FP8_QSTORE_MIN_ROWS</c> rows) writes the codes and scales a separate
    /// <c>quantize_fp8</c> writes from its f32 rows: with f32 scales (on the copy warpgroup's form) and in the block-scaled mode the MLP's
    /// outputs are bit-identical with the store on (from 256 rows) and off.
    /// </summary>
    [Fact]
    public void E4m3StoreMatchesSeparateQuantization()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8), "The device has no block_scaled_fp8.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SL_TEST_FP8_OUT") is not null, "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-fp8-store-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            // f32 scales: the store runs with the copy warpgroup (register_reallocation); block-scaled: with the block-scaled MMA.
            var modes = Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.RegisterReallocation) ? new[] { "0", "1" } : new[] { "1" };
            foreach (var mode in modes)
            {
                // The copy warpgroup is opt-in (SHARPLIGHT_FP8_WG=1, benchmarks.md section 92). The store serves only batches on 128-row
                // tiles, which the tile estimate may not choose for this small MLP on every SM count (1,024 rows of [1024 -> 512] take 64-row
                // tiles on the 82 SMs of an RTX PRO 4500, #547): a low tall-tile cost makes every run take them, so the store runs.
                const string Tall = "SHARPLIGHT_FP8_TALL_COST";
                RunChild([nameof(MlpOutput)], new() { ["SL_TEST_FP8_OUT"] = Path.Combine(dir, "store" + mode), [Switch] = mode, ["SHARPLIGHT_FP8_WG"] = "1", [Tall] = "0.01" }, 2);
                RunChild([nameof(MlpOutput)], new() { ["SL_TEST_FP8_OUT"] = Path.Combine(dir, "separate" + mode), [Switch] = mode, ["SHARPLIGHT_FP8_QSTORE_MIN_ROWS"] = "0", ["SHARPLIGHT_FP8_WG"] = "1", [Tall] = "0.01" }, 2);
                if (mode == "0")
                {
                    // The 9-warp form (no store): the copy warpgroup's products are the same bit for bit.
                    RunChild([nameof(MlpOutput)], new() { ["SL_TEST_FP8_OUT"] = Path.Combine(dir, "nine0"), [Switch] = mode, ["SHARPLIGHT_FP8_WG"] = "0", [Tall] = "0.01" }, 2);
                }

                foreach (int t in new[] { 300, 1024 })
                {
                    Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"separate{mode}.{t}")), File.ReadAllBytes(Path.Combine(dir, $"store{mode}.{t}")));
                    if (mode == "0")
                    {
                        Assert.Equal(File.ReadAllBytes(Path.Combine(dir, $"nine0.{t}")), File.ReadAllBytes(Path.Combine(dir, $"store0.{t}")));
                    }
                }
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// Child run of <see cref="WideTilesAreBitIdentical"/>: 1,100 rows of per-channel weights [512 → 3072] (single) and q / k / v
    /// 2048 + 512 + 512, checked against the checkpoint and written to the file <c>SL_TEST_FP8_WIDE_OUT</c> names.
    /// </summary>
    [Fact]
    public void WideOutput()
    {
        Gpu.Require();
        if (Environment.GetEnvironmentVariable("SL_TEST_FP8_WIDE_OUT") is not { } path || !Active())
        {
            return;
        }

        const int T = 1100, K = 512;
        var w = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, 3072L * K, 61, 0.05f), K, 11);
        var wq = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, 2048L * K, 62, 0.05f), K, 12);
        var wk = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, 512L * K, 63, 0.05f), K, 13);
        var wv = PerChannel(Rnd.WeightBytes(DataType.F8E4M3_B128, 512L * K, 64, 0.05f), K, 14);
        (TG, Value) Build(bool reference)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, K);
            Value M(string name, byte[] raw, int rows) => tg.B.MatMul(x, tg.W(name, DataType.F8E4M3_B128, new Shape(rows, K), reference ? Requantized(raw, K) : raw));
            tg.B.Output("y", M("w", w, 3072));
            tg.B.Output("q", M("wq", wq, 2048));
            tg.B.Output("k", M("wk", wk, 512));
            tg.B.Output("v", M("wv", wv, 512));
            return (tg, x);
        }

        var x = Rnd.ExactFp8((long)T * K, 15);
        var gpu = Build(false);
        var cpu = Build(true);
        var got = Diff.RunVulkan(gpu.Item1.B.Build(), [new Step(T, 0, (gpu.Item2, x))], maxTokens: T)[0];
        var want = Diff.RunCpu(cpu.Item1.B.Build(), [new Step(T, 0, (cpu.Item2, x))], maxTokens: T)[0];
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < got.Length; i++)
        {
            double err = Math.Abs(got[i] - want[i]) - (2e-3 + 1e-3 * Math.Abs(want[i]));
            Assert.True(err <= 0, $"wide T={T}: [{i}] {got[i]} vs {want[i]}");
        }

        File.WriteAllBytes(path, MemoryMarshal.AsBytes(got.AsSpan()).ToArray());
    }

    /// <summary>
    /// The 256-row tiles of the block-scaled FP8 GEMM (<c>F8N_WIDE</c>, #1341) give the 128-row tiles' outputs bit for bit: 1,100 rows over
    /// 24 weight tiles take one round of 256-row tiles (5 x 24 = 120 blocks) against two of 128-row tiles (9 x 24 = 216) on 170 or 188 SMs,
    /// so the lowering picks the wide tile there (on 82 SMs the 128-row tile: both runs then take it). The last tile ends 76 rows into its
    /// second half, past the activation rows. Child runs with <c>SHARPLIGHT_NATIVE_FP8_WIDE</c> 1 and 0; the copy warpgroup is required.
    /// </summary>
    [Fact]
    public void WideTilesAreBitIdentical()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8), "The device has no block_scaled_fp8.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.RegisterReallocation), "The device has no register_reallocation.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(Switch) == "1", "This is the child run.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-fp8-wide-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            foreach (var wide in new[] { "1", "0" })
            {
                // A low tall-tile cost keeps every batch on the 128-row tiles of gemm_fp8_tma.cu (not the 64-row tiles of gemm_fp8_native.cu).
                RunChild([nameof(WideOutput)], new()
                {
                    ["SL_TEST_FP8_WIDE_OUT"] = Path.Combine(dir, "wide" + wide), ["SHARPLIGHT_NATIVE_FP8_WIDE"] = wide, ["SHARPLIGHT_FP8_TALL_COST"] = "0.01",
                }, 1);
            }

            Assert.Equal(File.ReadAllBytes(Path.Combine(dir, "wide0")), File.ReadAllBytes(Path.Combine(dir, "wide1")));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>Runs <paramref name="methods"/> of this class in a child process with <c>SHARPLIGHT_FP8_BLOCK_SCALED=1</c> and <paramref name="environment"/>.</summary>
    private static void RunChild(string[] methods, Dictionary<string, string> environment, int total)
    {
        string host = Environment.ProcessPath ?? throw new InvalidOperationException("no process path");
        var info = new ProcessStartInfo(host) { RedirectStandardOutput = true, RedirectStandardError = true };
        if (Path.GetFileNameWithoutExtension(host) == "dotnet")
        {
            info.ArgumentList.Add(typeof(Fp8BlockScaledTests).Assembly.Location);
        }

        foreach (var method in methods)
        {
            info.ArgumentList.Add("-method");
            info.ArgumentList.Add($"{typeof(Fp8BlockScaledTests).FullName}.{method}");
        }

        info.Environment[Switch] = "1";
        // The child runs are told apart from the outer one by these variables (and may set the switch to 0).
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains($"Total: {total},", output);
        Assert.Contains("Failed: 0,", output);
    }

    /// <summary>Runs the GPU tests of this class in a child process with <c>SHARPLIGHT_FP8_BLOCK_SCALED=1</c>.</summary>
    [Fact]
    public void BlockScaledChildRun()
    {
        Gpu.Require();
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8), "The device has no block_scaled_fp8.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable(Switch) == "1", "This is the child run.");
        RunChild([nameof(MatMulMatchesE8m0Reference), nameof(DualMatchesE8m0Reference)], [], 5);
        // A low tall-tile cost puts every batch of the per-channel cases on the 128-row tiles (the block-scaled MMA; the dual pair
        // with its E4M3 store from 256 rows), whatever the SM count makes of these small matrices.
        RunChild([nameof(PerChannelWeightsMatchTheCheckpoint)], new() { ["SHARPLIGHT_FP8_TALL_COST"] = "0.01" }, 2);
    }
}
