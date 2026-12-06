using System.Diagnostics;
using Sharplight.Bio;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// Time per ESMFold pass (folding trunk + structure module) at 72 / 256 / 512 / 1000 residues (#1870, docs/benchmarks/1870.md). Opt-in
/// (SHARPLIGHT_FOLD_BENCH=1; device via SHARPLIGHT_FOLD_BENCH_DEVICE, default vulkan = the GPU under test; SHARPLIGHT_FOLD_BENCH_RUNS, default 3).
/// A pass is the difference of a prediction with 3 recycles (4 passes) and one without (1 pass) over 3, so the language model's time cancels; the
/// minimum over the runs after a warm-up (which compiles the length's trunk graph on a GPU).
/// </summary>
public class ProteinStructureTimingTests
{
    private const string Model = "esmfold_v1";
    private const string Residues = "ACDEFGHIKLMNPQRSTVWY";

    [Theory]
    [InlineData(72)]
    [InlineData(256)]
    [InlineData(512)]
    [InlineData(1000)]
    public async Task TimePerPass(int length)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_FOLD_BENCH") == "1", "Set SHARPLIGHT_FOLD_BENCH=1 to run.");
        Env.Init();
        Env.RequireModel(Env.Hf(Model));
        string device = Environment.GetEnvironmentVariable("SHARPLIGHT_FOLD_BENCH_DEVICE") ?? "vulkan";
        int runs = int.TryParse(Environment.GetEnvironmentVariable("SHARPLIGHT_FOLD_BENCH_RUNS"), out int r) ? r : 3;
        var ct = TestContext.Current.CancellationToken;
        var folder = LoadedModels.Get($"fold/{Model}/hf", Env.Device(device),
            () => TestHost.Load<IProteinStructurePredictor>(Env.Hf(Model), Env.Device(device)), null).Client;
        var random = new Random(length);
        string sequence = new([.. Enumerable.Range(0, length).Select(_ => Residues[random.Next(Residues.Length)])]);
        var warm = Stopwatch.StartNew();
        using (await folder.PredictStructureAsync(sequence, new ProteinStructureOptions { Recycles = 0 }, ct))
        {
        }

        double warmUp = warm.Elapsed.TotalSeconds;
        double one = double.MaxValue, four = double.MaxValue;
        for (int run = 0; run < runs; run++)
        {
            one = Math.Min(one, await Time(folder, sequence, 0, ct));
            four = Math.Min(four, await Time(folder, sequence, 3, ct));
        }

        string summary = $"L={length} {device}: first prediction (1 pass) {warmUp:F2} s, 1 pass {one:F3} s, 4 passes {four:F3} s, per pass {(four - one) / 3:F3} s";
        TestContext.Current.TestOutputHelper?.WriteLine(summary);
        Env.Summary[$"esmfold timing {device} {length}"] = summary;
    }

    private static async Task<double> Time(IProteinStructurePredictor folder, string sequence, int recycles, CancellationToken ct)
    {
        var watch = Stopwatch.StartNew();
        using (await folder.PredictStructureAsync(sequence, new ProteinStructureOptions { Recycles = recycles }, ct))
        {
        }

        return watch.Elapsed.TotalSeconds;
    }
}
