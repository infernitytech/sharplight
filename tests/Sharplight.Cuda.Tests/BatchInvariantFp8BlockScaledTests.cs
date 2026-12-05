using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Batch-invariant FP8 products in the block-scaled mode (#1507, <see cref="CompileOptions.BatchInvariant"/> on a device with
/// <see cref="DeviceFeatures.BlockScaledFp8"/>): the decode rows run <c>gemm_fp8_native.cu</c>'s 32- / 64-row tiles with <c>F8N_BLOCK_SCALED</c>,
/// the prompt rows <c>gemm_fp8_tma.cu</c>'s block-scaled 128-row and 256-row (<c>F8N_WIDE</c>) tiles; both sum an output's block-scaled MMAs
/// in one accumulator, K block by K block, and apply the weight rows' mantissa factors (#1339) after the K loop, so a row must come out
/// bit-identical alone and in any batch. Covered: a single product wide enough to take no K split (tensor-copy tiles for prompts), the dual
/// gate / up pair, a narrow product with the fixed K split of #1508 (split launch with the factor in its fix-up, sliced tiles above) and
/// a split residual product whose prompt tiles add the residual in their store before a row norm (#1648), each over weights mixing
/// per-channel rows (one non-power-of-two scale: factor != 1) with requantized ones.
/// </summary>
public sealed class BatchInvariantFp8BlockScaledTests
{
    private const int K = 4096;
    private const int Wide = 32768;
    private const int Inner = 4096;
    private const int Narrow = 1024;
    private const int Rows = 2048;

    [Fact]
    public void DecodeRowsMatchBlockScaledPromptTilesBitForBit()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipUnless(device.EnabledFeatures.Contains(DeviceFeatures.BlockScaledFp8) && device.EnabledFeatures.Contains(DeviceFeatures.TensorCopies),
            "No block-scaled FP8 MMA on this device.");

        var random = new Random(1507);
        var x = new float[(long)Rows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-batch-invariant-fp8-block-scaled");
        var fp8 = DataType.F8E4M3_B128;
        var input = tg.InF("x", TG.T, K);
        Value Weight(string name, int n, int seed) => tg.W(name, fp8, new Shape(n, K), PerChannel(Rnd.WeightBytes(fp8, (long)n * K, seed, 0.05f), seed));
        tg.B.Output("y", tg.B.MatMul(input, Weight("w", Wide, 71)));
        var gate = tg.B.MatMul(input, Weight("wg", Inner, 72));
        var up = tg.B.MatMul(input, Weight("wu", Inner, 73));
        tg.B.Output("h", tg.B.Mul(tg.B.Silu(gate), up));
        // Another activation (x + x, exact): the narrow product runs alone with its fixed K split instead of joining y's multi-output form.
        tg.B.Output("v", tg.B.MatMul(tg.B.Add(input, input), Weight("wv", Narrow, 74)));
        // A residual sublayer (#1648): s = x + x² · Woᵀ (another activation again; [4096 → 4096] takes the fixed K split on 128-188 SMs),
        // then a row norm. The prompt tiles add the residual in their store (F8N_RES, with the slices), the decode rows leave it to the norm.
        var s = tg.B.Add(input, tg.B.MatMul(tg.B.Mul(input, input), Weight("wo", Inner, 75)));
        tg.B.Output("s", s);
        tg.B.Output("n", tg.B.RmsNorm(s, tg.RandW("nw", DataType.F32, 1f, K), 1e-6f));
        var graph = tg.B.Build();
        (string Name, int Width)[] outputs = [("y", Wide), ("h", Inner), ("v", Narrow), ("s", K), ("n", K)];

        CompiledModel Compile(bool invariant) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = invariant },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        Dictionary<string, float[]> Run(CompiledModel m, int rows, bool profile)
        {
            m.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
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

            var result = new Dictionary<string, float[]>();
            foreach (var (name, width) in outputs)
            {
                var values = new float[(long)rows * width];
                m.GetOutput<float>(name, values);
                result[name] = values;
            }

            return result;
        }

        using var model = Compile(invariant: true);
        var full = Run(model, Rows, profile: true);

        // The products themselves: against the compile without the option (the same block-scaled weights and activations).
        using (var plain = Compile(invariant: false))
        {
            var expected = Run(plain, Rows, profile: false);
            foreach (var (name, width) in outputs)
            {
                for (int row = 0; row < Rows; row++)
                {
                    double scale = 0, error = 0;
                    for (long i = (long)row * width; i < (long)(row + 1) * width; i++)
                    {
                        scale = Math.Max(scale, Math.Abs(expected[name][i]));
                        error = Math.Max(error, Math.Abs(full[name][i] - expected[name][i]));
                    }

                    Assert.True(error <= 1e-4 * scale, string.Create(CultureInfo.InvariantCulture,
                        $"{name}: row {row} differs from the plain compile by {error} (largest |y| {scale})"));
                }
            }
        }

        var alone = new Dictionary<int, Dictionary<string, float[]>>();
        foreach (int rows in new[] { 1, 12, 16, 40 })
        {
            alone[rows] = Run(model, rows, profile: true);
        }

        foreach (int rows in new[] { 64, 65, 129, 300, 1024, Rows })
        {
            var batch = rows == Rows ? full : Run(model, rows, profile: true);
            foreach (var (small, values) in alone)
            {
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

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("gemm_fp8", StringComparison.Ordinal)).Distinct()));
        // Decode rows on gemm_fp8_native.cu, the large batches' unsplit products on the tensor-copy tiles.
        foreach (int rows in new[] { 1, 12, 16, 40 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("gemm_fp8_native", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("gemm_fp8_tma", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 1024, Rows })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("gemm_fp8_tma", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 1, 12, 16 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("split-k gemm_fp8_native", StringComparison.Ordinal));
        }

        // The residual product's prompt rows add the residual in the store of the tensor-copy tiles (#1648; sliced where the copy warpgroup
        // runs them), its decode rows store the product.
        bool slicedTensorCopies = device.EnabledFeatures.Contains(DeviceFeatures.RegisterReallocation);
        foreach (int rows in new[] { 129, 1024, Rows })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: matmul [{K}→{Inner}] ", StringComparison.Ordinal) && l.Contains("+residual", StringComparison.Ordinal)
                && l.Contains(slicedTensorCopies ? "gemm_fp8_tma" : "gemm_fp8_native", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 1, 12, 16, 40, 64 })
        {
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("+residual", StringComparison.Ordinal));
        }
    }

    /// <summary>
    /// <paramref name="raw"/> f8e4m3_b128 rows of <see cref="K"/> values with one scale per row (a per-channel checkpoint; not a power of
    /// two: kept exactly at load, the GEMM applies its mantissa after the K loop, #1339), except every third row, which keeps its
    /// differing block scales (requantized to powers of two).
    /// </summary>
    private static byte[] PerChannel(byte[] raw, int seed)
    {
        var rng = new Random(seed);
        int rowBytes = K / 128 * 132;
        for (int row = 0; row * rowBytes < raw.Length; row++)
        {
            if (row % 3 == 0)
            {
                continue;
            }

            float s = (float)(rng.NextDouble() * 3e-4 + 1e-5);
            for (int b = 0; b < K / 128; b++)
            {
                BitConverter.TryWriteBytes(raw.AsSpan(row * rowBytes + b * 132, 4), s);
            }
        }

        return raw;
    }
}
