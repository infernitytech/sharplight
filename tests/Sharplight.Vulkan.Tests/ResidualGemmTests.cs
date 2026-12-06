using System.Diagnostics;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The residual add of a fused <c>[Add]+RmsNorm</c> in the producing GEMM's store (#1149, <c>SHARPLIGHT_RESIDUAL_GEMM</c>): two transformer-style
/// sublayers (a projection added to the residual stream, then the row norm a second projection reads; its product added again and normalized)
/// over bf16, f16, block-scaled E4M3 and NVFP4 weights (the prompt GEMMs add the residual from 65 rows, smaller steps keep the norm's add;
/// NVFP4: the FP4 GEMM's <c>F4_RES</c> from 768 rows, #1554, so its cases take the long-K steps). Checked
/// against the CPU at step sizes every GEMM form serves (matvec, skinny GEMM, split-K, the decode and prompt tiles; a K for which the prompt
/// tiles run stream-K) and, in child runs with the switch on and off, bit for bit: the
/// GEMM's store computes the same f32 add the norm's launch did. On devices without the hand-written GEMMs (not CUDA) nothing changes.
/// The bf16 residual stream (#1483, <c>SHARPLIGHT_RESIDUAL_BF16=1</c>): s1 is then a bf16 plane from the residual stores' rows on, written by
/// the first GEMM, read by its norm and by the second GEMM's store (NVFP4: the FP4 store's <c>RES16_IN</c> / <c>RES16_OUT</c> from 768 rows, #1944).
/// </summary>
public sealed class ResidualGemmTests
{
    private const string OutVariable = "SL_TEST_RESIDUAL_GEMM_OUT";
    private const int Hidden = 512;

    /// <summary>Step sizes: the prompt tiles (150, 200, 65, 300), the FP8 decode forms / split-K (64, 40, 17), matvec and skinny GEMM (1, 8).</summary>
    private static readonly int[] s_steps = [150, 1, 40, 8, 200, 64, 65, 17, 300];

    /// <summary>Step sizes of the long-K case: stream-K walks of the prompt tiles (300, 2,048 rows on 82-188 SMs) and a decode step.</summary>
    private static readonly int[] s_longKSteps = [300, 1, 2048, 130];

    private static (TG Tg, Value[] Inputs) Build(string format, int k)
    {
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", TG.T, k);
        var r = tg.InF("r", TG.T, Hidden);
        var type = DataType.Get(format);
        var s1 = b.Add(r, b.MatMul(x, tg.RandW("w1", type, 0.03f, Hidden, k)));
        var n1 = b.RmsNorm(s1, tg.RandW("nw1", DataType.F32, 1f, Hidden), 1e-6f);
        var s2 = b.Add(s1, b.MatMul(n1, tg.RandW("w2", type, 0.03f, Hidden, Hidden)));
        b.Output("n2", b.RmsNorm(s2, tg.RandW("nw2", DataType.F32, 1f, Hidden), 1e-6f));
        b.Output("s2", s2);
        return (tg, [x, r]);
    }

    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int seed, int k) =>
    [
        (inputs[0], Rnd.F((long)rows * k, seed + 1)),
        (inputs[1], Rnd.F((long)rows * Hidden, seed + 2)),
    ];

    private static void Require(string format)
    {
        Gpu.Require();
        Assert.SkipWhen(format.StartsWith("f8", StringComparison.Ordinal) && !Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8),
            "The device has no fp8 matrices.");
    }

    /// <summary>Each step's outputs against the CPU's, within the 16-bit / E4M3 activations' error.</summary>
    private static void AssertClose(IReadOnlyList<float[]> got, IReadOnlyList<float[]> want, string what)
    {
        for (int s = 0; s < want.Count; s++)
        {
            double scale = want[s].Max(v => Math.Abs((double)v));
            for (int i = 0; i < want[s].Length; i++)
            {
                Assert.True(Math.Abs(got[s][i] - want[s][i]) <= 0.02 * scale, $"{what} step {s}: [{i}] {got[s][i]} vs {want[s][i]} (largest output {scale})");
            }
        }
    }

    /// <summary>
    /// Each step's outputs against the CPU's within the FP4 activations' error, which single outputs of random activations do not keep to a
    /// fraction of the largest output (up to ~8 %, with the switch on and off alike): the step's relative L2 error (0.104-0.106 on CUDA). The switch's exactness is
    /// <see cref="SwitchChangesNoBit"/>'s.
    /// </summary>
    private static void AssertCloseFp4(IReadOnlyList<float[]> got, IReadOnlyList<float[]> want, string what)
    {
        for (int s = 0; s < want.Count; s++)
        {
            double error = 0, norm = 0;
            for (int i = 0; i < want[s].Length; i++)
            {
                double d = got[s][i] - want[s][i];
                error += d * d;
                norm += (double)want[s][i] * want[s][i];
            }

            double relative = Math.Sqrt(error / Math.Max(norm, 1e-30));
            Assert.True(relative <= 0.15, $"{what} step {s}: relative L2 error {relative}");
        }
    }

    /// <summary>The steps against the CPU; a child run also writes the outputs to a file.</summary>
    [Theory]
    [InlineData("bf16", 1024)]
    [InlineData("f16", 1024)]
    [InlineData("f8e4m3_b128", 1024)]
    [InlineData("bf16", 4096)]
    [InlineData("f8e4m3_b128", 4096)]
    [InlineData("nvfp4_gs", 4096)]
    [InlineData("nvfp4", 4096)]
    public void MatchesCpu(string format, int k)
    {
        Require(format);
        var (tg, inputs) = Build(format, k);
        int[] rows = k > 1024 ? s_longKSteps : s_steps;
        var steps = rows.Select((n, i) => new Step(n, 0, Inputs(inputs, n, 100 * i, k))).ToList();
        var graph = tg.B.Build();
        int maxTokens = rows.Max();
        var got = Diff.RunVulkan(graph, steps, maxTokens: maxTokens);
        var want = Diff.RunCpu(graph, steps, maxTokens: maxTokens);
        if (format.StartsWith("nvfp4", StringComparison.Ordinal))
        {
            AssertCloseFp4(got, want, $"{format} K {k}");
        }
        else
        {
            AssertClose(got, want, $"{format} K {k}");
        }
        if (Environment.GetEnvironmentVariable(OutVariable) is { } path)
        {
            for (int s = 0; s < got.Count; s++)
            {
                File.WriteAllBytes($"{path}.{format}.{k}.{s}", MemoryMarshal.AsBytes(got[s].AsSpan()).ToArray());
            }
        }
    }

    /// <summary>With the switch on and off every step's outputs (the norm's and the residual stream) are the same bit for bit.</summary>
    [Fact]
    public void SwitchChangesNoBit()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written GEMMs.");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-residual-gemm-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "on"), ["SHARPLIGHT_RESIDUAL_GEMM"] = "1", ["SHARPLIGHT_RESIDUAL_BF16"] = "0" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "off"), ["SHARPLIGHT_RESIDUAL_GEMM"] = "0", ["SHARPLIGHT_RESIDUAL_BF16"] = "0" });
            var on = Directory.GetFiles(dir, "on.*").Select(f => Path.GetFileName(f)).Order(StringComparer.Ordinal).ToList();
            Assert.NotEmpty(on);
            foreach (string name in on)
            {
                string off = "off" + name[2..];
                Assert.True(File.ReadAllBytes(Path.Combine(dir, name)).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(dir, off))), $"{name[3..]} differs");
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    /// With the bf16 residual stream (child runs of <see cref="MatchesCpu"/>: the CPU's outputs within its tolerance) the steps below the
    /// residual stores' rows (64 and fewer; NVFP4: below 768) are the f32 stream's bit for bit, and the prompt steps of every case differ (the
    /// residual is rounded to bf16 there; NVFP4 from #1944 on, its 2,048-row step).
    /// </summary>
    [Fact]
    public void Bf16ResidualStreamRoundsOnlyPromptSteps()
    {
        Gpu.Require();
        Assert.SkipWhen(Environment.GetEnvironmentVariable(OutVariable) is not null, "This is the child run.");
        Assert.SkipUnless(Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.NativeGemmF16), "The device has no hand-written GEMMs.");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.ResidualGemm, "SHARPLIGHT_RESIDUAL_GEMM=0");
        string dir = Path.Combine(Path.GetTempPath(), $"sl-residual-bf16-{Environment.ProcessId}");
        Directory.CreateDirectory(dir);
        try
        {
            RunChild(new() { [OutVariable] = Path.Combine(dir, "on"), ["SHARPLIGHT_RESIDUAL_BF16"] = "1" });
            RunChild(new() { [OutVariable] = Path.Combine(dir, "off"), ["SHARPLIGHT_RESIDUAL_BF16"] = "0" });
            var rounded = new HashSet<string>();
            foreach (string path in Directory.GetFiles(dir, "on.*"))
            {
                // on.<format>.<k>.<step>
                string[] parts = Path.GetFileName(path).Split('.');
                string format = parts[1];
                int k = int.Parse(parts[2], System.Globalization.CultureInfo.InvariantCulture);
                int rows = (k > 1024 ? s_longKSteps : s_steps)[int.Parse(parts[3], System.Globalization.CultureInfo.InvariantCulture)];
                bool same = File.ReadAllBytes(path).AsSpan().SequenceEqual(File.ReadAllBytes(Path.Combine(dir, "off" + Path.GetFileName(path)[2..])));
                if (rows <= 64 || (format.StartsWith("nvfp4", StringComparison.Ordinal) && rows < 768))
                {
                    Assert.True(same, $"{format} K {k}, {rows} rows: differs from the f32 residual stream");
                }
                else if (!same)
                {
                    rounded.Add($"{format}.{k}");
                }
            }

            string[] expected = Gpu.Device!.EnabledFeatures.Contains(DeviceFeatures.MatrixFp8)
                ? ["bf16.1024", "bf16.4096", "f16.1024", "f8e4m3_b128.1024", "f8e4m3_b128.4096", "nvfp4.4096", "nvfp4_gs.4096"]
                : ["bf16.1024", "bf16.4096", "f16.1024"];
            Assert.Equal(expected, rounded.Order(StringComparer.Ordinal));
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
            info.ArgumentList.Add(typeof(ResidualGemmTests).Assembly.Location);
        }

        info.ArgumentList.Add("-method");
        info.ArgumentList.Add($"{typeof(ResidualGemmTests).FullName}.{nameof(MatchesCpu)}");
        foreach (var (name, value) in environment)
        {
            info.Environment[name] = value;
        }

        using var process = Process.Start(info) ?? throw new InvalidOperationException("child test run did not start");
        var stderr = process.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        string output = process.StandardOutput.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, $"child run failed ({process.ExitCode}):\n{output}\n{stderr.Result}");
        Assert.Contains("Total: 7,", output);
        Assert.Contains("Failed: 0,", output);
    }
}
