using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// Bidirectional (encoder) attention throughput on the Metal device (#1140): the attention shapes of real encoders, one graph holding only
/// the Attention node, timed per kernel with <c>SHARPLIGHT_MTL_PROFILE=1</c> (fastest GPU time of each launch over the runs). Explicit: run
/// with <c>-method "*AttentionThroughputTests*" -explicit only -showLiveOutput</c>; compare forms in separate processes
/// (<c>SHARPLIGHT_ATTN_FA_TM=0</c>), interleaved, as the M6's speed drifts.
/// </summary>
public sealed class AttentionThroughputTests(ITestOutputHelper output)
{
    public static TheoryData<string, int, int, int, bool> Shapes => new()
    {
        { "vit-l/dpt-large 384", 577, 16, 64, false },
        { "vit-l/dpt-large 384", 577, 16, 64, true },
        { "depth-anything-v2 518", 1369, 6, 64, false },
        { "depth-anything-v2 518", 1369, 6, 64, true },
        { "whisper-small encoder", 1500, 12, 64, false },
        { "whisper-small encoder", 1500, 12, 64, true },
        { "whisper-large-v3 encoder", 1500, 20, 64, false },
        { "sam vit-b global 1024", 4096, 12, 64, false },
        { "sam vit-b global 1024", 4096, 12, 64, true },
        { "siglip-so400m 384", 729, 16, 72, false },
        { "qwen2.5-vl vision 1024", 1024, 16, 80, false },
        { "vit head 128, 1024", 1024, 16, 128, false },
        { "sd3 dit 1024", 4096, 24, 64, false },
        { "flux dit 512", 1536, 24, 128, false },
    };

    [Theory(Explicit = true)]
    [MemberData(nameof(Shapes))]
    public void AttentionThroughput(string name, int rows, int heads, int d, bool strict)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        var tg = new TG("attention-bench");
        var q = tg.InF("q", Dim.Of(rows), heads, d);
        var k = tg.InF("k", Dim.Of(rows), heads, d);
        var v = tg.InF("v", Dim.Of(rows), heads, d);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(d)), ("causal", false))));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = rows, ContextLength = rows, MatrixPrecision = strict ? MatrixPrecision.Strict : MatrixPrecision.Reduced },
            DeviceReserveBytes = 0,
        });
        for (int i = 0; i < 3; i++)
        {
            var data = Rnd.F((long)rows * heads * d, i + 1, 2f);
            model.SetInput(graph.Inputs[i], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
        }

        var parameters = new RunParameters();
        var o = new float[rows * heads * d];
        int runs = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_RUNS") is { } r ? int.Parse(r, System.Globalization.CultureInfo.InvariantCulture) : 20;
        for (int i = 0; i < runs; i++)
        {
            model.Run(parameters);
        }

        model.GetOutput<float>("o", o);
        double flops = 4.0 * rows * rows * heads * d;
        double total = 0;
        var kernels = new List<string>();
        foreach (var segment in model.Segments.OfType<IProfiledSegment>())
        {
            foreach (var (kernel, value) in segment.ProfileData.OrderByDescending(kv => kv.Value.Ms))
            {
                total += value.MinMs;
                kernels.Add($"{kernel} {value.MinMs:F3}");
            }
        }

        output.WriteLine($"{name} T={rows} H={heads} D={d} {(strict ? "strict" : "reduced")}: gpu min {total:F3} ms ({flops / total / 1e9:F2} TFLOPS) [{string.Join(", ", kernels)}]");
    }
}
