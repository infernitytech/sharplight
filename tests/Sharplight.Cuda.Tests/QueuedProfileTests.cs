using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// CUDA's queued profile (#1721, <c>CudaQueuedProfile</c>): the launches of a profiled run go out behind a stream gate in chunks with a
/// timer stamp after each. A chain of more launches than a chunk holds must give the same outputs as an unprofiled run (program order kept,
/// the gate released every chunk) and one profile entry per launch with a non-negative time.
/// </summary>
public sealed class QueuedProfileTests
{
    [Fact]
    public void ProfiledChainAcrossChunksMatchesTheUnprofiledRun()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);

        const int Rows = 16;
        const int Width = 64;
        const int Layers = 150;
        var tg = new TG("cuda-queued-profile");
        var input = tg.InF("x", TG.T, Width);
        var h = input;
        for (int i = 0; i < Layers; i++)
        {
            h = tg.B.MatMul(h, tg.RandW($"w{i}", DataType.F32, 0.15f, Width, Width));
        }

        tg.B.Output("y", h);
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
            DeviceReserveBytes = 0,
        });

        var random = new Random(1721);
        var x = new float[Rows * Width];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 2 - 1);
        }

        var cuda = model.Segments.OfType<CudaSegment>().ToArray();
        Assert.NotEmpty(cuda);
        float[] Run(bool profile)
        {
            foreach (var segment in cuda)
            {
                segment.Profile = profile;
                segment.ResetProfile();
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            model.Run(parameters);
            var y = new float[Rows * Width];
            model.GetOutput<float>("y", y);
            return y;
        }

        var plain = Run(profile: false);
        var profiled = Run(profile: true);
        Assert.Equal(plain, profiled);

        int launches = cuda.Sum(s => s.ProfileData.Values.Sum(e => e.Count));
        Assert.True(launches >= Layers, $"{launches} profiled launches for {Layers} matmuls");
        Assert.All(cuda.SelectMany(s => s.ProfileData.Values), e => Assert.True(e.Ms >= 0 && double.IsFinite(e.Ms)));
        Assert.True(cuda.Sum(s => s.LastGpuMs) > 0);

        // The stream is released after every chunk: an unprofiled run afterwards still completes and agrees.
        Assert.Equal(plain, Run(profile: false));
    }
}
