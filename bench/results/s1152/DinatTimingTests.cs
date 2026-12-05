using System.Diagnostics;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

// Timing harness of #1152 (docs/benchmarks/1152.md): copy into tests/Sharplight.Vision.Tests and run bench/results/s1152/run.sh <label>.
// OneFormer DiNAT-L semantic graph on the test provider (SHARPLIGHT_TEST_PROVIDER), model in ~/models/vision/oneformer-ade20k-dinat-large.
public class DinatTimingTests
{
    [Fact]
    public void OneFormerDinatSemanticGraphTiming()
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_1152") is null)
        {
            return;
        }

        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/vision/oneformer-ade20k-dinat-large");
        var slot = Env.Vulkan() ?? Env.Cpu();
        var image = PngCodec.Read(Path.Combine(dir, "sharplight-sample.png"));
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [slot] }, TestContext.Current.CancellationToken);
        var extractor = model.Description.Component(Models.ModelComponentRoles.FeatureExtractor);
        var pixels = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey])).Process(image).Planes;
        var sw = Stopwatch.StartNew();
        using var semantic = model.CompileComponent(Models.ModelComponentRoles.VisionEncoder, Models.WellKnown.SemanticSegmentGraph, cancellationToken: TestContext.Current.CancellationToken);
        Console.WriteLine($"[1152] compile {sw.ElapsedMilliseconds} ms, nodes {semantic.Graph.Nodes.Count}, segments {semantic.Segments.Count}");
        var input = semantic.Graph.Inputs.First(v => v.Input!.Name == "pixels");
        var times = new List<double>();
        var gpu = new List<double>();
        var profiled = semantic.Segments.OfType<IProfiledSegment>().ToArray();
        var rp = new RunParameters();
        var output = new float[semantic.OutputShape(Models.WellKnown.SemanticLogitsOutput, rp).Aggregate(1L, (x, d) => x * d)];
        for (int i = 0; i < 13; i++)
        {
            semantic.SetInput<float>(input, pixels.Span);
            sw.Restart();
            semantic.Run(rp);
            semantic.GetOutput<float>(Models.WellKnown.SemanticLogitsOutput, output);
            times.Add(sw.Elapsed.TotalMilliseconds);
            gpu.Add(profiled.Sum(s => s.LastGpuMs));
        }

        Console.WriteLine($"[1152] runs ms: {string.Join(" / ", times.Select(t => t.ToString("F1")))}");
        Console.WriteLine($"[1152] gpu ms: {string.Join(" / ", gpu.Select(t => t.ToString("F1")))}");
        foreach (var s in profiled)
        {
            s.Profile = true;
            s.ResetProfile();
        }

        for (int i = 0; i < 2; i++)
        {
            semantic.SetInput<float>(input, pixels.Span);
            semantic.Run(new RunParameters());
        }

        foreach (var s in profiled)
        {
            Console.WriteLine($"[1152] profile (2 runs):\n{s.ProfileReport(40)}");
            s.Profile = false;
        }
    }
}
