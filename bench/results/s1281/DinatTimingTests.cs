using System.Diagnostics;
using System.Reflection;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

// Timing harness of #1281 (docs/benchmarks/1281.md): copy into tests/Sharplight.Vision.Tests and run bench/results/s1281/run.sh <label>.
// OneFormer DiNAT-L semantic graph on the test provider (SHARPLIGHT_TEST_PROVIDER=metal), model in ~/models/vision/oneformer-ade20k-dinat-large.
// One warm-up run, then SHARPLIGHT_BENCH_1281_RUNS (8) runs of SetInput + Run + GetOutput; prints wall and GPU times, the activation arena
// (the program's Activations buffer, read by reflection from the Metal segment) and the device memory of each segment.
public class DinatTimingTests
{
    [Fact]
    public void OneFormerDinatSemanticGraphTiming()
    {
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_1281") is null)
        {
            return;
        }

        int count = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_1281_RUNS"), out int r) ? r : 8;
        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/vision/oneformer-ade20k-dinat-large");
        var slot = Env.Vulkan() ?? Env.Cpu();
        var image = PngCodec.Read(Path.Combine(dir, "sharplight-sample.png"));
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = dir, Devices = [slot] }, TestContext.Current.CancellationToken);
        var extractor = model.Description.Component(Models.ModelComponentRoles.FeatureExtractor);
        var pixels = new ImageProcessor(ImageProcessorConfig.FromJson(extractor.Config[ImageProcessor.ComponentKey])).Process(image).Planes;
        var sw = Stopwatch.StartNew();
        using var semantic = model.CompileComponent(Models.ModelComponentRoles.VisionEncoder, Models.WellKnown.SemanticSegmentGraph, cancellationToken: TestContext.Current.CancellationToken);
        Console.WriteLine($"[1281] compile {sw.ElapsedMilliseconds} ms, nodes {semantic.Graph.Nodes.Count}, segments {semantic.Segments.Count}");
        foreach (var s in semantic.Segments)
        {
            var program = s.GetType().GetField("_program", BindingFlags.NonPublic | BindingFlags.Instance)?.GetValue(s);
            long arena = 0;
            int launches = 0;
            if (program is not null)
            {
                foreach (var b in (System.Collections.IEnumerable)program.GetType().GetProperty("Buffers")!.GetValue(program)!)
                {
                    if (b.GetType().GetProperty("Kind")!.GetValue(b)!.ToString() == "Activations")
                    {
                        arena += (long)b.GetType().GetProperty("Bytes")!.GetValue(b)!;
                    }
                }

                launches = ((System.Collections.ICollection)program.GetType().GetProperty("Launches")!.GetValue(program)!).Count;
            }

            Console.WriteLine($"[1281] segment {s.GetType().Name}: arena {arena / 1048576.0:F0} MiB, device memory {s.DeviceMemoryBytes / 1048576.0:F0} MiB, launches {launches}");
        }

        var input = semantic.Graph.Inputs.First(v => v.Input!.Name == "pixels");
        var times = new List<double>();
        var gpu = new List<double>();
        var profiled = semantic.Segments.OfType<IProfiledSegment>().ToArray();
        var rp = new RunParameters();
        var output = new float[semantic.OutputShape(Models.WellKnown.SemanticLogitsOutput, rp).Aggregate(1L, (x, d) => x * d)];
        for (int i = 0; i <= count; i++)
        {
            semantic.SetInput<float>(input, pixels.Span);
            sw.Restart();
            semantic.Run(rp);
            semantic.GetOutput<float>(Models.WellKnown.SemanticLogitsOutput, output);
            times.Add(sw.Elapsed.TotalMilliseconds);
            gpu.Add(profiled.Sum(s => s.LastGpuMs));
        }

        static double Median(IEnumerable<double> v)
        {
            var a = v.Order().ToArray();
            return a.Length % 2 == 1 ? a[a.Length / 2] : (a[(a.Length / 2) - 1] + a[a.Length / 2]) / 2;
        }

        Console.WriteLine($"[1281] runs ms (first = warm-up): {string.Join(" / ", times.Select(t => t.ToString("F1")))}");
        Console.WriteLine($"[1281] gpu ms: {string.Join(" / ", gpu.Select(t => t.ToString("F1")))}");
        Console.WriteLine($"[1281] median wall {Median(times.Skip(1)):F1} ms, gpu {Median(gpu.Skip(1)):F1} ms; first 4 after warm-up: wall {Median(times.Skip(1).Take(4)):F1}, gpu {Median(gpu.Skip(1).Take(4)):F1}");
        if (Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_1281_PROFILE") is null)
        {
            return;
        }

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
            Console.WriteLine($"[1281] profile (2 runs):\n{s.ProfileReport(5000)}");
            s.Profile = false;
        }
    }
}
