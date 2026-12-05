using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// gemm_kq_native's part-filled token tiles (#1655): the activation loader does not copy the tile rows past the batch (their stage rows
/// keep whatever the ring held), so the rows a part-filled batch shares with the whole-tile batch of the same tile size and K split must
/// come out bit for bit the same. Every batch here is one token tile (16, 32, 48 or 64 rows), so the split, which depends on the rows only
/// through the token tiles, is the same for the part and the whole batch.
/// </summary>
public sealed class KQuantPartTileTests
{
    [Theory]
    [InlineData("q4_k")]
    [InlineData("q6_k")]
    public void PartFilledTilesMatchWholeTilesBitForBit(string format)
    {
        const int K = 4096, N = 4096, MaxRows = 64;
        var type = format == "q6_k" ? DataType.Q6_K : DataType.Q4_K;
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions());

        var random = new Random(1655);
        var x = new float[(long)MaxRows * K];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-kq-part-tile");
        var input = tg.InF("x", TG.T, K);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", type, 0.05f, N, K)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = MaxRows, ContextLength = MaxRows },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(int rows)
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * K)));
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

            var y = new float[(long)rows * N];
            model.GetOutput<float>("y", y);
            return y;
        }

        foreach (var (whole, parts) in new (int, int[])[] { (16, [9, 12, 15]), (32, [17, 24, 31]), (48, [33, 40, 47]), (64, [49, 57, 63]) })
        {
            var full = Run(whole);
            foreach (int rows in parts)
            {
                // After a whole tile filled the ring, then the part batch.
                var part = Run(rows);
                int differing = 0;
                for (long i = 0; i < part.Length; i++)
                {
                    if (BitConverter.SingleToUInt32Bits(part[i]) != BitConverter.SingleToUInt32Bits(full[i]))
                    {
                        differing++;
                    }
                }

                Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                    $"[{K} -> {N}] {type}: {differing} of {part.Length} outputs at {rows} rows differ from the {whole}-row batch's"));
            }
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        // The products ran on gemm_kq_native (the point of the test), at every batch.
        foreach (int rows in new[] { 9, 16, 17, 32, 33, 48, 49, 64 })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("kq_native", StringComparison.Ordinal));
        }
    }
}
