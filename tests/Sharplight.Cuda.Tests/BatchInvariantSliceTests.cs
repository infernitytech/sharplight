using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Batch-invariant matmuls (#1471, <see cref="CompileOptions.BatchInvariant"/>) take one K split S for every row count: small batches run
/// the split-K gemm_cm2 launch and <c>splitk_reduce</c>, larger ones gemm_cm2 with <c>GEMM_SLICES</c> S (#1484), which sums the same K
/// slices in its registers in slice order and stores as the reduction does (row scales of the row-ranged f16 copy, the epilogue). Rows
/// must come out bit-identical either way: a batch's leading rows alone (split-K) against the same rows in large batches (in-workgroup
/// slices on 32- and 48-row tiles). Narrow products split K on every GPU (one column tile row of 1,024 outputs); some activation rows
/// exceed f16's range, so the row-ranged copy scales them.
/// </summary>
public sealed class BatchInvariantSliceTests
{
    [Theory]
    [InlineData(1024, 1024, "bf16", false)]
    [InlineData(1024, 1024, "bf16", true)]
    [InlineData(3584, 1024, "bf16", true)]
    [InlineData(1024, 1024, "q8_0", false)]
    [InlineData(2048, 1024, "q4_k", true)]
    public void SliceSumsMatchSplitKBitForBit(int k, int n, string format, bool bias)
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
        var random = new Random(1484);
        var x = new float[(long)Rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        // Rows past f16's range (the row-ranged copy scales them; split-K's reduction and the slice form's store undo the scale).
        foreach (int row in new[] { 0, 5, 100, 1500 })
        {
            for (int j = 0; j < k; j += 7)
            {
                x[(long)row * k + j] *= 50000f;
            }
        }

        var tg = new TG("cuda-batch-invariant-slices");
        var input = tg.InF("x", TG.T, k);
        var y = tg.B.MatMul(input, tg.RandW("w", type, 0.05f, n, k));
        if (bias)
        {
            var b = new float[n];
            for (int i = 0; i < n; i++)
            {
                b[i] = (float)(random.NextDouble() - 0.5);
            }

            y = tg.B.Add(y, tg.Const("b", b, n));
        }

        tg.B.Output("y", y);
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows, BatchInvariant = true },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(int rows)
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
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

        // The products themselves (bias, undone row scales): the large batch against the compile without the option (other arithmetic).
        using (var plain = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
            DeviceReserveBytes = 0,
        }))
        {
            plain.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            plain.Run(parameters);
            var expected = new float[(long)Rows * n];
            plain.GetOutput<float>("y", expected);
            var actual = Run(Rows);
            for (int row = 0; row < Rows; row++)
            {
                double scale = 0, error = 0;
                for (long i = (long)row * n; i < (long)(row + 1) * n; i++)
                {
                    scale = Math.Max(scale, Math.Abs(expected[i]));
                    error = Math.Max(error, Math.Abs(actual[i] - expected[i]));
                }

                // The plain compile runs quantized weights on q8_1 activations (int8 GEMM): ~3e-3 of the row's largest output.
                Assert.True(error <= (type == DataType.BF16 ? 2e-3 : 1e-2) * scale, string.Create(CultureInfo.InvariantCulture,
                    $"[{k} -> {n}] {type}: row {row} differs from the plain compile by {error} (largest |y| {scale})"));
            }

            launches.Clear();
        }

        var alone = new Dictionary<int, float[]>();
        foreach (int rows in new[] { 1, 7, 33 })
        {
            alone[rows] = Run(rows);
        }

        foreach (int rows in new[] { 1000, 1501, Rows })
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
                    $"[{k} -> {n}] {type}{(bias ? " + bias" : "")}: {differing} of {values.Length} outputs of the first {small} rows differ in the {rows}-row batch"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal)).Distinct()));
        // The small batches ran the split-K launch and its reduction, the large ones the in-workgroup slices.
        foreach (int rows in new[] { 1, 7, 33 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("splitk_reduce", StringComparison.Ordinal));
        }

        foreach (int rows in new[] { 1000, 1501, Rows })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains(" slices", StringComparison.Ordinal));
            Assert.DoesNotContain(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("splitk_reduce", StringComparison.Ordinal));
        }
    }
}
