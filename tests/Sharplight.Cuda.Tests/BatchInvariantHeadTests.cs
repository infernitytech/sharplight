using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Batch-invariant output heads (#1639): wide products (a vocabulary head) and long K slices under <see cref="CompileOptions.BatchInvariant"/>
/// stage 128-value K blocks in gemm_cm2's tiles of up to 64 rows (<c>GraphLowerer.InvariantDeepK</c>), while the 128-row tiles and the
/// in-workgroup slices keep 64-value blocks. The MMAs chain in K order either way, so a row must come out bit-identical alone (deep blocks)
/// and in a large batch (64-value blocks). Plain compiles on Ada and Blackwell take the deep blocks too (#1657, #1690, <c>GraphLowerer.PlainDeepK</c>): bf16 rows
/// of 17-64-row batches (gemm_cm2's 32- / 48- / 64-row tiles, or gemm_f16_native's unsplit K-split decode form where its tiles fill half the SMs,
/// #2101 / #2423) match those of 200- / 300-row batches (gemm_f16_native, the same K order).
/// </summary>
public sealed class BatchInvariantHeadTests
{
    [Theory]
    [InlineData(4096, 65536, "q8_0")]
    [InlineData(4096, 65536, "bf16")]
    [InlineData(4096, 65536, "q4_k")]
    [InlineData(4096, 65536, "bf16", false)]
    public void DeepBlocksMatchBatchesBitForBit(int k, int n, string format, bool batchInvariant = true)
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
        if (!batchInvariant)
        {
            // GraphLowerer.PlainDeepK: only CUDA devices with the int8 MMA GEMM (Ada 8.9, Blackwell 12.x) take 128-value K blocks in plain
            // compiles; elsewhere (Ampere, Hopper) or with SHARPLIGHT_GEMM_DEEP_K=0, the 17-64-row tiles keep 64-value blocks and their sums
            // differ from the 128-row tiles' (#1695: the RTX 5090 failed this case before #1690 enabled the rule on 12.x).
            var cudaDevice = (CudaDevice)device;
            Assert.SkipUnless(cudaDevice.EnabledFeatures.Contains(DeviceFeatures.NativeGemmInt8)
                && FeatureToggles.ReadBool("SHARPLIGHT_GEMM_DEEP_K") is not false,
                $"Plain compiles keep 64-value K blocks on compute capability {cudaDevice.Properties.ComputeCapability} (GraphLowerer.PlainDeepK).");
        }

        const int Rows = 300;
        var random = new Random(1639);
        var x = new float[(long)Rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        // A row past f16's range (the row-ranged copy scales it).
        for (int j = 0; j < k; j += 5)
        {
            x[j] *= 40000f;
        }

        var tg = new TG("cuda-batch-invariant-head");
        var input = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", type, 0.05f, n, k)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = batchInvariant },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(int rows)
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
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var result = new float[(long)rows * n];
            model.GetOutput<float>("y", result);
            return result;
        }

        var alone = new Dictionary<int, float[]>();
        // Plain compiles serve smaller batches on the matvec / skinny kernels, whose sums differ.
        foreach (int rows in batchInvariant ? new[] { 1, 7, 40, 64 } : [17, 32, 40, 64])
        {
            alone[rows] = Run(rows);
        }

        foreach (int rows in new[] { 200, Rows })
        {
            var batch = Run(rows);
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
                    $"[{k} -> {n}] {type}: {differing} of {values.Length} outputs of the first {small} rows differ in the {rows}-row batch"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("gemm_cm2", StringComparison.Ordinal)).Distinct()));
        // Plain compiles may serve the 17-64-row batches on gemm_f16_native's unsplit K-split decode form instead (#2101: where its decode
        // tiles fill half the SMs, as this head's on the RTX 4090), which chains the whole K like the prompt form (#2423).
        string first = batchInvariant ? "T=1: " : "T=17: ";
        Assert.Contains(launches, l => l.StartsWith(first, StringComparison.Ordinal) && (l.Contains("gemm_cm2", StringComparison.Ordinal)
            || (!batchInvariant && l.Contains("gemm_f16_native", StringComparison.Ordinal))));
    }

    [Theory]
    [InlineData(4096, 151936, "q8_0")]
    [InlineData(4096, 151936, "bf16")]
    [InlineData(4096, 151936, "q4_k")]
    [InlineData(4096, 151936, "q6_k")]
    [InlineData(4096, 12288, "q8_0")]
    [InlineData(4096, 24576, "q8_0")]
    [InlineData(4096, 32768, "q8_0")]
    [InlineData(4096, 65536, "q8_0")]
    [InlineData(5120, 65536, "q8_0")]
    [InlineData(4096, 16384, "q8_0")]
    [InlineData(4096, 20480, "q8_0")]
    [InlineData(5120, 17408, "q8_0")]
    [InlineData(5120, 34816, "q8_0")]
    [InlineData(4096, 6144, "q8_0")]
    [InlineData(12288, 4096, "q8_0")]
    [InlineData(4096, 32768, "bf16")]
    public void HeadTiming(int k, int n, string format)
    {
        Assert.SkipUnless(Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_HEAD_TIMING") == "1", "timing only on request");
        var type = format switch
        {
            "q8_0" => DataType.Q8_0,
            "q4_k" => DataType.Q4_K,
            "q6_k" => DataType.Q6_K,
            _ => DataType.BF16,
        };
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        const int Rows = 64;
        var random = new Random(1639);
        var x = new float[(long)Rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-batch-invariant-head");
        var input = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", type, 0.05f, n, k)));
        var graph = tg.B.Build();
        bool invariant = Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_HEAD_PLAIN") != "1";
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = invariant },
            DeviceReserveBytes = 0,
        });

        var cuda = model.Segments.OfType<CudaSegment>().ToArray();
        foreach (int rows in new[] { 1, 2, 4, 8, 16, 17, 24, 32, 48, 63, 64 })
        {
            model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            for (int i = 0; i < 20; i++)
            {
                model.Run(parameters);
            }

            foreach (var segment in cuda)
            {
                segment.Profile = false;
                foreach (var (key, value) in segment.ProfileData)
                {
                    TestContext.Current.SendDiagnosticMessage(string.Create(CultureInfo.InvariantCulture,
                        $"T={rows}: {key.Trim()} {value.Ms / value.Count * 1000:F1} us (min {value.MinMs * 1000:F1})"));
                }
            }
        }
    }
}
