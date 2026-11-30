using System.Diagnostics;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// Diagnostics for #420: Z-Image-Turbo's transformer from unsloth's F16 GGUF, whose feed-forward down projections are marked
/// <see cref="Graph.StandardOps.F32ActivationsAttribute"/>, on a GPU against the CPU (which keeps f32 activations for marked matmuls) on
/// the same synthetic inputs, plus the GPU's time per denoising pass. Runs only with <c>SHARPLIGHT_ZIMAGE_F16=vulkan|cuda</c> (cuda also
/// needs <c>SHARPLIGHT_TEST_CUDA=1</c>); <c>SHARPLIGHT_ZIMAGE_F16_SIZE</c> sets the image size (default 512). The CPU pass takes minutes.
/// </summary>
[Collection(LargeModelCollection.Name)]
public sealed class ZImageMarkedPrecisionTests
{
    private static readonly string Folder = Path.Combine(Env.ZImageRoot, "Z-Image-Turbo");
    private static readonly string Gguf = Path.Combine(Env.ZImageRoot, "gguf", "z-image-turbo-F16.gguf");

    private static Dictionary<string, string> Companions() => new()
    {
        [AuxiliaryRoles.TextEncoder] = File.Exists(Env.Qwen3FourBGguf) ? Env.Qwen3FourBGguf : Path.Combine(Folder, "text_encoder"),
        [AuxiliaryRoles.Vae] = Path.Combine(Folder, "vae", "diffusion_pytorch_model.safetensors"),
    };

    [Fact]
    public void F16TransformerOnTheGpuMatchesTheCpu()
    {
        string? provider = Environment.GetEnvironmentVariable("SHARPLIGHT_ZIMAGE_F16");
        Assert.SkipWhen(provider is not ("vulkan" or "cuda"), "SHARPLIGHT_ZIMAGE_F16=vulkan|cuda not set");
        Assert.SkipUnless(File.Exists(Gguf) && Directory.Exists(Folder), "the Z-Image-Turbo F16 GGUF or its companions missing");
        var slot = Env.Device(provider!);
        Assert.SkipWhen(slot is null, $"no {provider} device");
        int size = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_ZIMAGE_F16_SIZE"), out int s) ? s : 512;
        var dims = new Dictionary<string, long> { [DiffusionGraphs.Height] = size, [DiffusionGraphs.Width] = size };

        float[] gpu;
        double[] times;
        Dictionary<string, float[]> inputs;
        using (var model = Env.Load(Gguf, slot!, Companions()))
        {
            (gpu, times, inputs) = Run(model, dims, null, passes: 5);
        }

        float[] cpu;
        using (var model = Env.Load(Gguf, Env.Cpu(), Companions()))
        {
            (cpu, _, _) = Run(model, dims, inputs, passes: 1);
        }

        var (maxAbs, rms) = Env.Compare(gpu, cpu);
        TestContext.Current.SendDiagnosticMessage(
            $"Z-Image-Turbo F16 {size}x{size} {provider}: relative RMS {rms:E2} (max {maxAbs:E2}) from the CPU; GPU ms per pass {string.Join(" ", times.Select(t => t.ToString("F1")))}");
        Assert.True(rms < 2e-2, $"relative RMS {rms}");
    }

    /// <summary>
    /// Runs the denoise graph on seeded inputs (or <paramref name="given"/>) <paramref name="passes"/> times; returns the last prediction,
    /// the wall time of each pass after the first and the inputs.
    /// </summary>
    private static (float[] Prediction, double[] Times, Dictionary<string, float[]> Inputs) Run(TaskModel model, Dictionary<string, long> dims,
        Dictionary<string, float[]>? given, int passes)
    {
        using var compiled = model.CompileComponent(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise,
            new Dictionary<string, long> { [DiffusionGraphs.BatchSymbol] = 1 }, dims);
        var parameters = new RunParameters();
        if (compiled.Graph.Inputs.Any(i => i.Shape.Rank > 0 && i.Shape[0].IsSymbolic))
        {
            parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        }

        var inputs = given ?? [];
        var rng = new Random(420);
        foreach (var value in compiled.Graph.Inputs)
        {
            if (!inputs.TryGetValue(value.Name, out var data))
            {
                long count = value.Shape.Dims.Aggregate(1L, (a, d) => a * (d.IsSymbolic ? 1 : d.Fixed));
                data = value.Name switch
                {
                    DiffusionGraphs.Timestep => [.. Enumerable.Repeat(0.5f, (int)count)],
                    DiffusionGraphs.ContextMask => [.. Enumerable.Range(0, (int)count).Select(i => i < 64 ? 1f : 0f)],
                    _ => [.. Enumerable.Range(0, (int)count).Select(_ => Gaussian(rng))],
                };
                inputs[value.Name] = data;
            }

            compiled.SetInput<float>(value, data);
        }

        var times = new List<double>();
        for (int p = 0; p < passes; p++)
        {
            var stopwatch = Stopwatch.StartNew();
            compiled.Run(parameters);
            var shape = compiled.OutputShape(DiffusionGraphs.Prediction, parameters);
            var result = new float[shape.Aggregate(1L, (a, b) => a * b)];
            compiled.GetOutput<float>(DiffusionGraphs.Prediction, result);
            if (p > 0)
            {
                times.Add(stopwatch.Elapsed.TotalMilliseconds);
            }

            if (p == passes - 1)
            {
                return (result, [.. times], inputs);
            }
        }

        throw new InvalidOperationException("no pass");
    }

    private static float Gaussian(Random rng)
        => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
}
