using System.Diagnostics;
using Sharplight.Classification;

namespace Sharplight.Embeddings.Tests;

public class GlinerBench1859
{
    [Fact]
    public async Task Bench_gliner_small_64_texts()
    {
        string dev = Environment.GetEnvironmentVariable("BENCH1166_DEVICE") ?? "vulkan";
        var (model, client) = TestHost.Load<IEntityExtractor>(Env.Hf("gliner/" + (Environment.GetEnvironmentVariable("BENCH1166_MODEL") ?? "gliner_small-v2.1")), Env.Device(dev), maxBatchTokens: 8192);
        var ct = TestContext.Current.CancellationToken;
        string[] names = ["Marie Curie", "Albert Einstein", "Niels Bohr", "Lise Meitner", "Max Planck", "Enrico Fermi", "Paul Dirac", "Erwin Schrodinger"];
        string[] cities = ["Paris", "Berlin", "Copenhagen", "Vienna", "Rome", "Cambridge", "Zurich", "Munich"];
        string[] texts = [.. Enumerable.Range(0, 64).Select(i => $"{names[i % 8]} moved to {cities[(i / 8) % 8]} in {1900 + i} to work for the University of {cities[(i / 8) % 8]} on physics.")];
        string[] types = ["person", "city", "organization", "date"];
        string Mem()
        {
            var psi = new System.Diagnostics.ProcessStartInfo("nvidia-smi", "--query-compute-apps=pid,used_memory --format=csv,noheader") { RedirectStandardOutput = true };
            using var p = System.Diagnostics.Process.Start(psi)!;
            string o = p.StandardOutput.ReadToEnd();
            p.WaitForExit();
            return string.Join(";", o.Split('\n').Where(l => l.StartsWith(Environment.ProcessId + ",", StringComparison.Ordinal)));
        }
        string mem0 = Mem();
        var r = await client.ExtractAsync(texts, types, null, ct);
        string mem1 = Mem();
        object? groups = client.GetType().GetField("_maxGroups", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(client);
        int n = r.Sum(x => x.Entities.Count);
        var compiled = (Sharplight.Runtime.CompiledModel?)client.GetType().GetField("_compiled", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)?.GetValue(client);
        compiled?.TakeSegmentTimings();
        double best = double.MaxValue;
        var all = new List<double>();
        int runs = int.Parse(Environment.GetEnvironmentVariable("BENCH1166_RUNS") ?? "10");
        for (int k = 0; k < runs; k++)
        {
            var sw = Stopwatch.StartNew();
            await client.ExtractAsync(texts, types, null, ct);
            all.Add(sw.Elapsed.TotalSeconds);
            best = Math.Min(best, sw.Elapsed.TotalSeconds);
        }
        string line = $"BENCH1166 groups={groups} mem(load)={mem0} mem(run)={mem1} dev={dev} provider={Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")} entities={n} runs=[{string.Join(", ", all.Select(s => (s * 1000).ToString("F1")))}] ms best={64 / best:F1} texts/s median={64 / all.Order().ElementAt(all.Count / 2):F1} texts/s";
        line += Environment.NewLine + compiled?.TakeSegmentTimings();
        foreach (var seg in (compiled?.Segments ?? []).OfType<Sharplight.Runtime.IProfiledSegment>())
        {
            foreach (var kv in seg.ProfileData.OrderByDescending(kv => kv.Value.Ms).Take(40))
            {
                line += Environment.NewLine + $"  {kv.Value.Ms / runs,9:F3} ms/req  n={kv.Value.Count / (runs + 1),5}/req  min={kv.Value.MinMs * 1000:F1} us  {kv.Key}";
            }
        }
        TestContext.Current.SendDiagnosticMessage(line);
        File.AppendAllText(Path.Combine(Environment.GetEnvironmentVariable("HOME")!, "scratch/1859/results.txt"), line + Environment.NewLine);
        (client as IDisposable)?.Dispose();
        model.Dispose();
    }
}
