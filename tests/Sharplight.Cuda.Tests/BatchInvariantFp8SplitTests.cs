using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Batch-invariant FP8 products (#1508, <see cref="CompileOptions.BatchInvariant"/>): block-scaled E4M3 weights on the hand-written FP8 GEMM
/// whose decode grid does not fill the GPU take one K split S for every row count. Small decode batches (up to 16 rows) run
/// <c>gemm_fp8_native.cu</c>'s split launch (<c>F8N_KS</c>; the last block of each output tile adds the slices' partials in slice order),
/// larger ones its decode-form (32- / 64-row) and prompt (64- / 128-row) tiles with <c>F8N_SLICES</c> S, which sum the same slices in
/// each block and add them in the same order. Rows must come out bit-identical either way: a batch's leading rows alone against the same
/// rows in larger batches.
/// </summary>
public sealed class BatchInvariantFp8SplitTests
{
    [Theory]
    [InlineData(4096, 1024)]
    [InlineData(4096, 4096)]
    [InlineData(12288, 1024)]
    public void SplitDecodeMatchesSlicedTilesBitForBit(int k, int n)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);

        const int Rows = 1024;
        var random = new Random(1508);
        var x = new float[(long)Rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-batch-invariant-fp8-split");
        var input = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", DataType.Get("f8e4m3_b128"), 0.05f, n, k)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = true },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(CompiledModel m, int rows, bool profile)
        {
            m.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = m.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = profile;
                segment.ResetProfile();
            }

            m.Run(parameters);
            if (profile)
            {
                launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            }

            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var result = new float[(long)rows * n];
            m.GetOutput<float>("y", result);
            return result;
        }

        // The products themselves: the large batch against the compile without the option (the same E4M3 products, unsplit sums).
        using (var plain = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
            DeviceReserveBytes = 0,
        }))
        {
            var expected = Run(plain, Rows, profile: false);
            var actual = Run(model, Rows, profile: false);
            for (int row = 0; row < Rows; row++)
            {
                double scale = 0, error = 0;
                for (long i = (long)row * n; i < (long)(row + 1) * n; i++)
                {
                    scale = Math.Max(scale, Math.Abs(expected[i]));
                    error = Math.Max(error, Math.Abs(actual[i] - expected[i]));
                }

                Assert.True(error <= 1e-4 * scale, string.Create(CultureInfo.InvariantCulture,
                    $"[{k} -> {n}]: row {row} differs from the plain compile by {error} (largest |y| {scale})"));
            }
        }

        var alone = new Dictionary<int, float[]>();
        foreach (int rows in new[] { 1, 12, 16 })
        {
            alone[rows] = Run(model, rows, profile: true);
        }

        foreach (int rows in new[] { 33, 64, 65, 300, Rows })
        {
            var batch = Run(model, rows, profile: true);
            foreach (var (small, values) in alone)
            {
                int differing = 0;
                for (long i = 0; i < values.Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(values[i]) != BitConverter.SingleToUInt32Bits(batch[i]))
                    {
                        differing++;
                    }
                }

                Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                    $"[{k} -> {n}]: {differing} of {values.Length} outputs of the first {small} rows differ in the {rows}-row batch"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal)).Distinct()));
        // The small decode batches ran the split launch (whose blocks reduce, no reduction launch), the larger ones the sliced tiles.
        foreach (int rows in new[] { 1, 12, 16 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("fp8 native split-k gemm_fp8_native", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("splitk_reduce", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 33, 64, 65, 300, Rows })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("gemm_fp8_native", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("split-k", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// The dual gate / up pair (#1638), which takes no K split: up to 16 rows on the 32-row decode tiles with the deeper cp.async ring,
    /// 17-32 on the three-stage ring, then the 64-row and prompt tiles. The activation rows past a batch are not copied into the tiles
    /// (their stage rows hold whatever the ring held before), so a batch's rows must come out bit-identical alone and in larger batches,
    /// and match the compile without the option.
    /// </summary>
    [Fact]
    public void DualDecodeMatchesLargerBatchesBitForBit()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);

        const int K = 4096, N = 4096, Rows = 1024;
        var random = new Random(1638);
        var x = new float[(long)Rows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-batch-invariant-fp8-dual");
        var input = tg.InF("x", TG.T, K);
        var fp8 = DataType.Get("f8e4m3_b128");
        var gate = tg.B.MatMul(input, tg.RandW("wg", fp8, 0.05f, N, K));
        var up = tg.B.MatMul(input, tg.RandW("wu", fp8, 0.05f, N, K));
        tg.B.Output("h", tg.B.Mul(tg.B.Silu(gate), up));
        var graph = tg.B.Build();

        CompiledModel Compile(bool invariant) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = invariant },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(CompiledModel m, int rows)
        {
            m.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = m.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            m.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var result = new float[(long)rows * N];
            m.GetOutput<float>("h", result);
            return result;
        }

        using var model = Compile(invariant: true);
        // A large batch first, so the small batches' tiles run over shared memory that held other rows.
        var full = Run(model, Rows);
        using (var plain = Compile(invariant: false))
        {
            var expected = Run(plain, Rows);
            for (int row = 0; row < Rows; row++)
            {
                double scale = 0, error = 0;
                for (long i = (long)row * N; i < (long)(row + 1) * N; i++)
                {
                    scale = Math.Max(scale, Math.Abs(expected[i]));
                    error = Math.Max(error, Math.Abs(full[i] - expected[i]));
                }

                Assert.True(error <= 1e-4 * scale, string.Create(CultureInfo.InvariantCulture,
                    $"row {row} differs from the plain compile by {error} (largest |h| {scale})"));
            }
        }

        var alone = new Dictionary<int, float[]>();
        foreach (int rows in new[] { 1, 3, 16, 17, 40 })
        {
            alone[rows] = Run(model, rows);
        }

        foreach (int rows in new[] { 32, 64, 65, 300, Rows })
        {
            var batch = rows == Rows ? full : Run(model, rows);
            foreach (var (small, values) in alone.Where(a => a.Key <= rows))
            {
                int differing = 0;
                for (long i = 0; i < values.Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(values[i]) != BitConverter.SingleToUInt32Bits(batch[i]))
                    {
                        differing++;
                    }
                }

                Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                    $"{differing} of {values.Length} outputs of the first {small} rows differ in the {rows}-row batch"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal)).Distinct()));
        foreach (int rows in new[] { 1, 3, 16, 17, 32, 40, 64 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: matmul2", StringComparison.Ordinal) && l.Contains("gemm_fp8_native", StringComparison.Ordinal));
        }
    }
}
