// VerifyStep <model> <cuda|vulkan> <drafts,..> <depths,..>: median/min wall ms of a speculative step of 1+drafts rows of one sequence.
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Bench;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Samples;

using var runtime = new SampleRuntime(services => services.AddCudaProvider());
if (!runtime.Providers.TryFind(args[1], out var provider)) throw new Exception("no provider");
var device = provider.OpenDevice(BenchDevices.SelectMany(provider, 1).First(), new DeviceOptions());
using var model = LlmModel.Load(runtime.Loader, args[0], new LlmLoadOptions
{
    Devices = [new DeviceSlot { Device = device }], ContextLength = 5200, MaxBatchTokens = 512, DeviceSampling = false,
});
var rng = new Random(3);
foreach (int k in args[2].Split(',').Select(int.Parse))
{
    using var decoder = model.CreateBatchDecoder(1, maxLogitsRows: k + 1, draftTokens: k);
    foreach (int depth in args[3].Split(',').Select(int.Parse))
    {
        var times = new List<double>();
        for (int rep = 0; rep < 4; rep++)
        {
            decoder.Reset(0);
            int[] tokens = [.. Enumerable.Range(0, depth + 60 * (k + 1)).Select(_ => rng.Next(100, 20000))];
            for (int s = 0; s < depth; s += 512)
            {
                int n = Math.Min(512, depth - s);
                decoder.Step([new SequenceInput(0, tokens.AsMemory(s, n), WantLogits: s + n == depth)]);
            }

            for (int i = 0; i < 60; i++)
            {
                var sw = Stopwatch.StartNew();
                decoder.Step([new SequenceInput(0, tokens.AsMemory(depth + i * (k + 1), k + 1), LogitsRows: k + 1, Speculative: true)]);
                if (rep > 0 && i >= 10) times.Add(sw.Elapsed.TotalMilliseconds);
            }
        }

        times.Sort();
        Console.WriteLine($"drafts {k} depth {depth}: median {times[times.Count / 2]:F3} min {times[0]:F3}");
    }
}
