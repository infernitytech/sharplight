using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// PP-OCR's convolutions with their batch norms (#1552): the importer writes the raw (input-channel-reversed) convolution and transposed
/// convolution with <c>.norm.scale</c> / <c>.shift</c>, the graph builders normalize after them, and the optimizer folds the normalization
/// into the convolutions. Checked against the batch norm computed directly in double precision.
/// </summary>
public class PpOcrBatchNormTests
{
    private const int Inputs = 3;
    private const int Outputs = 4;
    private const int Side = 5;
    private const float Eps = 1e-5f;

    private static float[] Values(int count, int seed, float offset = 0f, float scale = 0.5f)
    {
        var random = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => offset + (((float)random.NextDouble() * 2f) - 1f) * scale)];
    }

    private static void AddNorm(SafetensorsWriter writer, string norm, int seed)
    {
        writer.AddF32(norm + ".weight", [Outputs], Values(Outputs, seed, 1f));
        writer.AddF32(norm + ".bias", [Outputs], Values(Outputs, seed + 1));
        writer.AddF32(norm + ".running_mean", [Outputs], Values(Outputs, seed + 2));
        writer.AddF32(norm + ".running_var", [Outputs], Values(Outputs, seed + 3, 1f));
    }

    // (y − μ) · γ / √(σ² + ε) + β of the norm written by AddNorm.
    private static double Normalize(double y, int o, int seed)
        => ((y - Values(Outputs, seed + 2)[o]) * Values(Outputs, seed, 1f)[o] / Math.Sqrt(Values(Outputs, seed + 3, 1f)[o] + (double)Eps)) + Values(Outputs, seed + 1)[o];

    [Fact]
    public void Convolutions_with_their_batch_norms_fold_and_match_the_reference()
    {
        var convWeight = Values(Outputs * Inputs * 9, 1);
        var upWeight = Values(Inputs * Outputs * 4, 2);
        var upBias = Values(Outputs, 3);
        var writer = new SafetensorsWriter()
            .AddF32("conv.weight", [Outputs, Inputs, 3, 3], convWeight)
            .AddF32("up.weight", [Inputs, Outputs, 2, 2], upWeight)
            .AddF32("up.bias", [Outputs], upBias);
        AddNorm(writer, "conv_norm", 10);
        AddNorm(writer, "up_norm", 20);
        string path = Path.Combine(Path.GetTempPath(), $"ppocr-bn-{Guid.NewGuid():N}.safetensors");
        writer.Write(path);
        try
        {
            using var file = SafetensorsFile.Open(path);
            var weights = new PpOcrHfWeights(file.Tensors, Eps);
            weights.ConvNorm("conv", "conv_norm", "det.conv", reverseInputChannels: true);
            weights.TransposedNorm("up", "up_norm", "det.up");
            var mapped = weights.Finish("pp_ocr_test");
            Assert.Contains("det.conv.norm.scale", mapped.Keys);
            Assert.DoesNotContain("det.conv.bias", mapped.Keys);
            Assert.Contains("det.up.norm.shift", mapped.Keys);

            var b = new GraphBuilder("ppocr", mapped.GetValueOrDefault);
            var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(1, Inputs, Side, Side));
            var u = b.Input("u", InputRole.Other, DataType.F32, new Shape(1, Inputs, 3, 3));
            b.Output("conv", PpLcNetV3Backbone.Conv(b, x, "det.conv", (1, 1), 1));
            b.Output("up", PpOcrAdapter.Transposed(b, u, "det.up"));
            var optimized = GraphOptimizer.Default.Optimize(b.Build()).Graph;
            Assert.Equal(["Conv", "ConvTranspose"], optimized.Nodes.Select(n => n.Op.Name).Order(StringComparer.Ordinal));

            var xs = Values(Inputs * Side * Side, 4, scale: 1f);
            var us = Values(Inputs * 9, 5, scale: 1f);
            var (conv, up) = Run(optimized, xs, us);

            for (int o = 0; o < Outputs; o++)
            {
                for (int h = 0; h < Side; h++)
                {
                    for (int w = 0; w < Side; w++)
                    {
                        double sum = 0;
                        for (int i = 0; i < Inputs; i++)
                        {
                            for (int kh = 0; kh < 3; kh++)
                            {
                                for (int kw = 0; kw < 3; kw++)
                                {
                                    int y = h + kh - 1;
                                    int z = w + kw - 1;
                                    if (y >= 0 && y < Side && z >= 0 && z < Side)
                                    {
                                        // The stem's input channels are reversed: model channel i reads image channel Inputs − 1 − i.
                                        sum += convWeight[(((o * Inputs) + (Inputs - 1 - i)) * 9) + (kh * 3) + kw] * xs[(((i * Side) + y) * Side) + z];
                                    }
                                }
                            }
                        }

                        Assert.Equal(Normalize(sum, o, 10), conv[(((o * Side) + h) * Side) + w], 4);
                    }
                }
            }

            for (int o = 0; o < Outputs; o++)
            {
                for (int h = 0; h < 6; h++)
                {
                    for (int w = 0; w < 6; w++)
                    {
                        double sum = upBias[o];
                        for (int i = 0; i < Inputs; i++)
                        {
                            sum += upWeight[(((i * Outputs) + o) * 4) + ((h % 2) * 2) + (w % 2)] * us[(((i * 3) + (h / 2)) * 3) + (w / 2)];
                        }

                        Assert.Equal(Normalize(sum, o, 20), up[(((o * 6) + h) * 6) + w], 4);
                    }
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static (float[] Conv, float[] Up) Run(ComputeGraph graph, float[] x, float[] u)
    {
        IExecutionProvider provider = new CpuProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "The CPU provider is not available");
        using var compiled = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = provider.OpenDevice(provider.GetDevices()[0]) }],
            Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1 },
            DeviceReserveBytes = 0,
        });
        compiled.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(x.AsSpan()));
        compiled.SetInput(graph.Inputs[1], MemoryMarshal.AsBytes(u.AsSpan()));
        var parameters = new RunParameters();
        parameters.Scalars["n_past"] = 0;
        compiled.Run(parameters);
        var conv = new float[Outputs * Side * Side];
        var up = new float[Outputs * 36];
        compiled.GetOutput<float>("conv", conv);
        compiled.GetOutput<float>("up", up);
        return (conv, up);
    }
}
