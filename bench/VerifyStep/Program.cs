// VerifyStep <model> <cuda|vulkan> <drafts,..> <depths,..>: median/min wall ms of a speculative step of 1+drafts rows of one sequence.
// VerifyStep <model> <cuda|vulkan> <rows,..> <depths,..> plain <runs>: the same of plain prompt steps of <runs> sequences with <rows> new rows each on
// cached prefixes (runs 0: one sequence in a single-sequence session). One A/B arm per process (--toggle NAME=VALUE).
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Bench;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;

args = BenchToggles.Take(args);
bool plain = args.Length > 4 && args[4] == "plain";
int runs = plain ? int.Parse(args[5]) : 0;
int[] depths = [.. args[3].Split(',').Select(int.Parse)];
using var runtime = new SampleRuntime(services => services.AddCudaProvider());
if (!runtime.Providers.TryFind(args[1], out var provider)) throw new Exception("no provider");
var device = provider.OpenDevice(BenchDevices.SelectMany(provider, 1).First(), new DeviceOptions());
using var model = new LlmModel(TaskModel.Load(runtime.Loader, new LlmLoadOptions
{
    ModelPath = args[0],
    Devices = [new DeviceSlot { Device = device }], ContextLength = plain ? depths.Max() + 2048 : 5200, MaxBatchTokens = 512, DeviceSampling = false,
}));
var rng = new Random(3);
if (plain)
{
    // runs 0 = the single-sequence session (it cannot roll back, so its depth grows by the timed steps); else a decoder of at least two slots.
    int sequences = Math.Max(1, runs);
    using var decoder = model.CreateBatchDecoder(runs == 0 ? 1 : Math.Max(2, runs), maxLogitsRows: Math.Max(2, runs));
    int[] tokens = [.. Enumerable.Range(0, depths.Max() + 2048).Select(_ => rng.Next(100, 20000))];
    var clock = Stopwatch.StartNew();
    foreach (int depth in depths)
    {
        foreach (int rows in args[2].Split(',').Select(int.Parse))
        {
            int steps = runs == 0 ? Math.Min(40, 1536 / rows) : 60;
            int warm = steps / 4;
            var times = new List<double>();
            for (int rep = 0; rep < (runs == 0 ? 4 : 2); rep++)
            {
                for (int seq = 0; seq < sequences; seq++)
                {
                    if (runs > 0 && decoder.Length(seq) >= depth)
                    {
                        decoder.Truncate(seq, depth);
                        continue;
                    }

                    decoder.Reset(seq);
                    for (int s = 0; s < depth; s += 512)
                    {
                        int n = Math.Min(512, depth - s);
                        decoder.Step([new SequenceInput(seq, tokens.AsMemory(s, n), WantLogits: s + n == depth)]);
                    }
                }

                // The GPU clocks of Vulkan rise only after about a second of load (#629).
                do
                {
                    for (int i = 0; i < steps; i++)
                    {
                        SequenceInput[] inputs = [.. Enumerable.Range(0, sequences).Select(seq => new SequenceInput(seq, tokens.AsMemory(decoder.Length(seq), rows), WantLogits: true))];
                        var sw = Stopwatch.StartNew();
                        decoder.Step(inputs);
                        if (i >= warm && clock.ElapsedMilliseconds > 1000)
                        {
                            times.Add(sw.Elapsed.TotalMilliseconds);
                        }

                        for (int seq = 0; runs > 0 && seq < sequences; seq++)
                        {
                            decoder.Truncate(seq, depth);
                        }
                    }
                }
                while (runs > 0 && times.Count == 0);
            }

            times.Sort();
            Console.WriteLine($"plain runs {runs} rows {rows} depth {depth}: median {times[times.Count / 2]:F3} min {times[0]:F3}");
        }
    }

    return;
}

foreach (int k in args[2].Split(',').Select(int.Parse))
{
    using var decoder = model.CreateBatchDecoder(1, maxLogitsRows: k + 1, draftTokens: k);
    foreach (int depth in depths)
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
