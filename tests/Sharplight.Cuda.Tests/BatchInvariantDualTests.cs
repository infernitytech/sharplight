using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Batch-invariant gate / up pairs on the dual gemm_cm2 forms (#1584, <see cref="CompileOptions.BatchInvariant"/>): decode-sized batches run
/// the split-K dual launch and <c>splitk_reduce_dual</c>, larger ones the dual gemm_cm2 with <c>GEMM_SLICES</c>, unsplit pairs the dual
/// gemm_cm2 with its staged store; each applies the SiLU · mul group on the two sums. The pair's output must equal, bit for bit, that of the
/// separate batch-invariant products and the group's own launch (the same graph with the products as outputs too, so they are not fused) at
/// every row count, and a batch's leading rows alone must equal the same rows in large batches. Some activation rows exceed f16's range
/// (row-ranged copy: the row scales are undone on both sums before the group).
/// </summary>
public sealed class BatchInvariantDualTests
{
    [Theory]
    [InlineData(1024, 3584, "bf16", true)]
    [InlineData(1024, 1024, "bf16", false)]
    [InlineData(1024, 2048, "q8_0", true)]
    [InlineData(2048, 1024, "q4_k", false)]
    [InlineData(512, 16384, "bf16", true)]
    public void DualPairMatchesSeparateProductsBitForBit(int k, int n, string format, bool ranged)
    {
        var type = format switch
        {
            "q8_0" => DataType.Q8_0,
            "q4_k" => DataType.Q4_K,
            _ => DataType.BF16,
        };
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);

        const int Rows = 2048;
        var random = new Random(1584);
        var x = new float[(long)Rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        if (ranged)
        {
            foreach (int row in new[] { 0, 5, 100, 1500 })
            {
                for (int j = 0; j < k; j += 7)
                {
                    x[(long)row * k + j] *= 50000f;
                }
            }
        }

        ComputeGraph Build(bool separate)
        {
            var tg = new TG(separate ? "cuda-batch-invariant-pair-separate" : "cuda-batch-invariant-pair-dual");
            var input = tg.InF("x", TG.T, k);
            var gate = tg.B.MatMul(input, tg.RandW("wg", type, 0.05f, n, k));
            var up = tg.B.MatMul(input, tg.RandW("wu", type, 0.05f, n, k));
            tg.B.Output("h", tg.B.Mul(tg.B.Silu(gate), up));
            if (separate)
            {
                // Products with another consumer: two batch-invariant matmuls and the group's own launch.
                tg.B.Output("g", gate);
                tg.B.Output("u", up);
            }

            return tg.B.Build();
        }

        var dualGraph = Build(separate: false);
        var separateGraph = Build(separate: true);
        CompiledModel Compile(ComputeGraph graph) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = true },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(CompiledModel model, ComputeGraph graph, int rows, string tag)
        {
            model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"{tag} T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var result = new float[(long)rows * n];
            model.GetOutput<float>("h", result);
            return result;
        }

        int[] rowCounts = [1, 7, 33, 100, 1000, 1501, Rows];
        var dual = new Dictionary<int, float[]>();
        using (var model = Compile(dualGraph))
        {
            foreach (int rows in rowCounts)
            {
                dual[rows] = Run(model, dualGraph, rows, "dual");
            }
        }

        string what = string.Create(CultureInfo.InvariantCulture, $"[{k} -> {n}] {type}{(ranged ? " ranged" : "")}");
        using (var model = Compile(separateGraph))
        {
            foreach (int rows in rowCounts)
            {
                var expected = Run(model, separateGraph, rows, "separate");
                int differing = 0;
                for (long i = 0; i < expected.Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(expected[i]) != BitConverter.SingleToUInt32Bits(dual[rows][i]))
                    {
                        differing++;
                    }
                }

                Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                    $"{what}: {differing} of {expected.Length} outputs of the dual pair differ from the separate products at {rows} rows"));
            }
        }

        foreach (int small in new[] { 1, 7, 33 })
        {
            foreach (int rows in new[] { 1000, Rows })
            {
                int differing = 0;
                for (long i = 0; i < dual[small].Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(dual[small][i]) != BitConverter.SingleToUInt32Bits(dual[rows][i]))
                    {
                        differing++;
                    }
                }

                Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                    $"{what}: {differing} of {dual[small].Length} outputs of the first {small} rows differ in the {rows}-row batch"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(what + ": " + string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal) || l.Contains("fused", StringComparison.Ordinal)).Distinct()));
        // Every row count of the pair ran a dual form; the separate graph did not.
        foreach (int rows in rowCounts)
        {
            Assert.Contains(launches, l => l.StartsWith($"dual T={rows}: ", StringComparison.Ordinal) && l.Contains(" invariant", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"dual T={rows}: ", StringComparison.Ordinal) && l.Contains("splitk_reduce ", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"separate T={rows}: ", StringComparison.Ordinal) && l.Contains(" invariant", StringComparison.Ordinal));
        }
    }
}
