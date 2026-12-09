using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Tests;

/// <summary>
/// A GPU segment drops the host copy of every lazily derived weight (<see cref="WeightInfo.Derived"/>) once it uploaded it (#1895, the GPU
/// side of #1886's CPU fix): a chain of projections over derived weights compiles with each weight produced once, and a later read of any of
/// them produces it again (it was released, not kept in the managed heap beside the device copy). The weights are diagonal, so the result
/// (<c>x</c> times the product of the diagonals) checks the uploaded bytes too. Shared by the CUDA, Vulkan and Metal suites.
/// <para>
/// With <c>produceAfterUpload</c> the background materializer starts only after the copy loop
/// (<see cref="WeightMaterialization.ProduceAfterUpload"/>), the order a load gets when other loads of the process keep the shared load
/// threads busy. In the full CUDA suite the f32 case then produced every weight twice (#2545): its split-f16 scales read the weight after the
/// copy loop had uploaded and released it — the race #2550 fixed, deterministic in this variant.
/// </para>
/// </summary>
internal static class DerivedWeightUploadCheck
{
    private const int Width = 64;
    private const int Rows = 8;
    /// <summary>More weights than the background materializer's threads, so the copy loop overtakes some of them.</summary>
    private const int Layers = 12;

    /// <summary>Compiles and runs the chain on <paramref name="device"/> and checks the produce counts and the result.</summary>
    /// <param name="device">The device to compile for.</param>
    /// <param name="type">The weights' type (f32 weights are uploaded with split-f16 scales computed from them, f16 ones alone).</param>
    /// <param name="produceAfterUpload">Start the background materializer only after the copy loop (see the class remarks).</param>
    public static void Run(IComputeDevice device, DataType type, bool produceAfterUpload = false)
    {
        var produced = new int[Layers];
        var tg = new TG($"derived-upload-{type}");
        var x = tg.InF("x", TG.T, Width);
        var h = x;
        for (int layer = 0; layer < Layers; layer++)
        {
            int l = layer;
            string name = $"w{layer}";
            tg.Weights[name] = WeightInfo.Derived(name, type, new Shape(Width, Width), () =>
            {
                Interlocked.Increment(ref produced[l]);
                return Diagonal(type, Scale(l));
            });
            h = tg.B.MatMul(h, tg.B.Weight(name));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        WeightMaterialization.ProduceAfterUpload.Value = produceAfterUpload;
        CompiledModel model;
        try
        {
            model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
                DeviceReserveBytes = 0,
            });
        }
        finally
        {
            WeightMaterialization.ProduceAfterUpload.Value = false;
        }

        using var owned = model;

        Assert.All(produced, count => Assert.Equal(1, count));

        var input = new float[Rows * Width];
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = MathF.Sin(i * 0.37f);
        }

        var parameters = new RunParameters();
        parameters.Symbols["T"] = Rows;
        model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(input.AsSpan()));
        model.Run(parameters);
        var output = new float[Rows * Width];
        model.GetOutput<float>("y", output);
        float product = Enumerable.Range(0, Layers).Aggregate(1f, (p, l) => p * Scale(l));
        for (int i = 0; i < output.Length; i++)
        {
            Assert.Equal(input[i] * product, output[i], 2e-2f * MathF.Abs(input[i]) + 1e-4f);
        }

        // Released after the upload: a read produces the weight again.
        var bytes = new byte[tg.Weights["w0"].ByteSize];
        for (int layer = 0; layer < Layers; layer++)
        {
            tg.Weights[$"w{layer}"].Source.Read(0, bytes);
        }

        Assert.All(produced, count => Assert.Equal(2, count));
    }

    private static float Scale(int layer) => 0.9f + 0.02f * layer;

    private static byte[] Diagonal(DataType type, float value)
    {
        var values = new float[Width * Width];
        for (int i = 0; i < Width; i++)
        {
            values[i * Width + i] = value;
        }

        if (type == DataType.F32)
        {
            return MemoryMarshal.AsBytes(values.AsSpan()).ToArray();
        }

        var half = values.Select(v => (Half)v).ToArray();
        return MemoryMarshal.AsBytes(half.AsSpan()).ToArray();
    }
}
