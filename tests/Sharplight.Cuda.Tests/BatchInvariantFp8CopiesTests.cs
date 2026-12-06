using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The E4M3 copies batch-invariant FP8 compiles keep since #1697 (<see cref="CompileOptions.BatchInvariant"/>): the dual gate / up pair's
/// E4M3 store (<c>QOUT</c> of <c>gemm_fp8_tma.cu</c>, from <c>Fp8StoreMinRows</c>: 1,536 rows) and the row norm's E4M3 copy of its FP8 readers' input
/// (<c>AddFp8CopyOutput</c>, from <c>NormCopyPrefillMinRows</c>). Smaller steps quantize the f32 rows in a separate quantize_fp8 launch;
/// both copies must give its codes and scales bit for bit, so a row comes out the same alone (decode rows: quantize_fp8) and in a large
/// batch (prompt rows: the copies). A transformer block's shape: n = RmsNorm(x) read by two FP8 products (q / k-like), then
/// down(silu(gate(x)) · up(x)) — neither the norm's output nor the pair's is a segment output, so both copies apply.
/// </summary>
public sealed class BatchInvariantFp8CopiesTests
{
    private const int K = 4096;
    private const int Inner = 12288;
    private const int Rows = 2048;

    [Fact]
    public void DecodeRowsMatchPromptRowsOnTheE4M3CopiesBitForBit()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipUnless(device.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8) && device.EnabledFeatures.Contains(DeviceFeatures.TensorCopies),
            "No block-scaled FP8 MMA on this device.");

        var random = new Random(1697);
        var x = new float[(long)Rows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-batch-invariant-fp8-copies");
        var fp8 = DataType.F8E4M3_B128;
        var input = tg.InF("x", TG.T, K);
        Value Weight(string name, int n, int k, int seed) => tg.W(name, fp8, new Shape(n, k), Rnd.WeightBytes(fp8, (long)n * k, seed, 0.05f));
        var normed = tg.B.RmsNorm(input, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f);
        tg.B.Output("q", tg.B.MatMul(normed, Weight("wq", K, K, 81)));
        tg.B.Output("k", tg.B.MatMul(normed, Weight("wk", 1024, K, 82)));
        var gate = tg.B.MatMul(input, Weight("wg", Inner, K, 83));
        var up = tg.B.MatMul(input, Weight("wu", Inner, K, 84));
        tg.B.Output("d", tg.B.MatMul(tg.B.Mul(tg.B.Silu(gate), up), Weight("wd", K, Inner, 85)));
        var graph = tg.B.Build();
        (string Name, int Width)[] outputs = [("q", K), ("k", 1024), ("d", K)];

        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = true },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        Dictionary<string, float[]> Run(int rows)
        {
            model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var result = new Dictionary<string, float[]>();
            foreach (var (name, width) in outputs)
            {
                var values = new float[(long)rows * width];
                model.GetOutput<float>(name, values);
                result[name] = values;
            }

            return result;
        }

        var alone = new Dictionary<int, Dictionary<string, float[]>>();
        foreach (int rows in new[] { 1, 12, 16, 40 })
        {
            alone[rows] = Run(rows);
        }

        foreach (int rows in new[] { 17, 64, 256, 300, 1024, 1535, 1536, Rows })
        {
            var batch = Run(rows);
            foreach (var (small, values) in alone)
            {
                if (small > rows)
                {
                    continue;
                }

                foreach (var (name, _) in outputs)
                {
                    int differing = 0;
                    for (long i = 0; i < values[name].Length; i++)
                    {
                        if (BitConverter.SingleToUInt32Bits(values[name][i]) != BitConverter.SingleToUInt32Bits(batch[name][i]))
                        {
                            differing++;
                        }
                    }

                    Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                        $"{name}: {differing} of {values[name].Length} outputs of the first {small} rows differ in the {rows}-row batch"));
                }
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        // The pair stores the E4M3 rows of down's input from 1,536 rows under the option (QOUT, BatchInvariantFp8StoreMinRows), and down's
        // input is quantized separately only below that.
        foreach (int rows in new[] { 1536, Rows })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("e4m3 out", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 1, 12, 16, 40, 1024, 1535 })
        {
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("e4m3 out", StringComparison.Ordinal));
        }

        // The norm writes q / k's E4M3 rows from 17 rows: then the only quantize_fp8 launch quantizes x for the gate / up pair.
        int Quantizes(int rows) => launches.Count(l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("quantize_fp8", StringComparison.Ordinal));
        Assert.True(Quantizes(1) > Quantizes(Rows), string.Create(CultureInfo.InvariantCulture,
            $"{Quantizes(1)} quantize_fp8 launches at 1 row, {Quantizes(Rows)} at {Rows}: the E4M3 copies did not replace any"));
    }
}
