using System.Diagnostics;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.AndroidSample;

/// <summary>
/// The ONNX part of the sample: mnist-12 compiled once for the CPU device (batch 1), then run on 28×28 images (white digit on black,
/// values 0-1, as in MNIST).
/// </summary>
internal sealed class DigitClassifier : IDisposable
{
    /// <summary>The image side in pixels.</summary>
    public const int Side = 28;

    private readonly IComputeDevice device;
    private readonly CompiledModel compiled;
    private readonly ComputeGraph graph;
    private readonly RunParameters run = new();

    /// <summary>Imports and compiles the model.</summary>
    /// <param name="cpu">The CPU provider.</param>
    /// <param name="info">The CPU device.</param>
    /// <param name="path">The mnist-12 ONNX file.</param>
    public DigitClassifier(CpuProvider cpu, DeviceInfo info, string path)
    {
        var watch = Stopwatch.StartNew();
        graph = new ArchitectureCatalog([new OnnxGraphAdapter()])
            .Build(new ModelSourceSet { Primary = OnnxImporter.Open(path, new OnnxImportOptions()) })
            .Graph(OnnxGraphAdapter.MainGraph);
        device = cpu.OpenDevice(info);
        compiled = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { SymbolBounds = new Dictionary<string, long> { [OnnxGraphAdapter.BatchSymbol] = 1 } },
        });
        run.Symbols[OnnxGraphAdapter.BatchSymbol] = 1;
        LoadTime = watch.Elapsed;
    }

    /// <summary>The time import and compilation took.</summary>
    public TimeSpan LoadTime { get; }

    /// <summary>Classifies one image.</summary>
    /// <param name="pixels">28 × 28 values, row by row, 0 (background) to 1 (ink).</param>
    /// <returns>The probabilities of the digits 0-9 (softmax of the model's scores) and the run time.</returns>
    public (float[] Probabilities, TimeSpan Time) Classify(ReadOnlySpan<float> pixels)
    {
        if (pixels.Length != Side * Side)
        {
            throw new ArgumentException($"expected {Side * Side} pixels, got {pixels.Length}", nameof(pixels));
        }

        var watch = Stopwatch.StartNew();
        compiled.SetInput(graph.Inputs[0], pixels);
        compiled.Run(run);
        var (outputName, _) = graph.Outputs.First();
        var scores = new float[10];
        compiled.GetOutput<float>(outputName, scores);
        var elapsed = watch.Elapsed;
        float max = scores.Max();
        float sum = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] = MathF.Exp(scores[i] - max);
            sum += scores[i];
        }

        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] /= sum;
        }

        return (scores, elapsed);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        compiled.Dispose();
        device.Dispose();
    }
}
