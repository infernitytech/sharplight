using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>The RoundNvfp4 op (NVFP4 fake quantization) on the device against the CPU provider (bit for bit), and its kernel's code generation.</summary>
public sealed class Nvfp4Tests
{
    /// <summary>Groups with scales from below 2^-9 to above 448, all-zero groups and values on and next to the e2m1 boundaries.</summary>
    internal static float[] Data(int groups, int seed)
    {
        var rng = new Random(seed);
        var x = new float[groups * 16];
        for (int g = 0; g < groups; g++)
        {
            double magnitude = Math.Pow(10, (rng.NextDouble() * 9) - 5);
            int kind = rng.Next(10);
            float s = (float)Math.Pow(2, rng.Next(-9, 9)) * (1 + rng.Next(8) / 8f);
            for (int i = 0; i < 16; i++)
            {
                double v = (rng.NextDouble() * 2) - 1;
                float[] edges = [0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5f, 6f];
                x[(g * 16) + i] = kind switch
                {
                    0 => 0f,
                    1 => (float)(v * magnitude * 1e-4),
                    2 => (float)(v * magnitude * 1e4),
                    3 => (i == 0 ? 6f : edges[rng.Next(edges.Length)]) * s * (rng.Next(2) == 0 ? 1 : -1),
                    4 => (i == 0 ? 6f : MathF.BitIncrement(edges[rng.Next(edges.Length)])) * s,
                    5 => (i == 0 ? 6f : MathF.BitDecrement(edges[rng.Next(edges.Length)])) * -s,
                    _ => (float)(v * magnitude),
                };
            }
        }

        return x;
    }

    [Theory]
    [InlineData(64, 1)]
    [InlineData(4096, 2)]
    public void MatchesTheCpu(int cols, int seed)
    {
        Gpu.Require();
        var tg = new TG();
        var x = tg.InF("x", TG.T, cols);
        tg.B.Output("y", tg.B.RoundNvfp4(x));
        var steps = new[] { 1, 5, 33 }.Select((t, i) => new Step(t, 0, (x, Data(t * cols / 16, seed + i)))).ToList();
        Diff.Check("RoundNvfp4", tg.B.Build(), steps, 0, 0, maxTokens: 64, what: $"[T, {cols}]");
    }

    [Fact]
    public void KernelCompilesToEveryCodeTarget()
    {
        var compiler = new SlangCompiler();
        foreach (var target in new[] { ShaderTarget.SpirV, ShaderTarget.CudaSource, ShaderTarget.Metal })
        {
            var kernel = compiler.CompileLibrary("nvfp4.slang", "main", target, new Dictionary<string, string> { ["SG"] = "32" }, null, TestContext.Current.CancellationToken);
            Assert.NotEmpty(kernel.Code);
        }
    }
}
