using System.Globalization;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The E4M3 row store of the dual FP8 gate / up GEMM's decode forms (#2348, <c>GraphLowerer.Fp8DecodeStore</c>: <c>F8N_QSTORE</c> of
/// <c>gemm_fp8_native.cu</c>'s decode tiles and tail split, <c>F8D_QSTORE</c> of <c>gemm_fp8_decode.cu</c>, <c>fp8_group_store.cu</c>): the
/// block completing a 128-value group writes the codes and scales quantize_fp8 would write from the f32 outputs, so down's output is the
/// same bit for bit as with the separate quantize_fp8 launch. The reference is the same graph with gate · up also a segment output, which
/// keeps the f32 rows and the readers' quantize_fp8 (the store applies only to values the FP8 GEMMs alone read).
/// </summary>
public sealed class Fp8DecodeStoreTests
{
    private const int MaxRows = 64;

    // Gemma 4 E4B's MLP ([2560 -> 2 x 10240], 320 dual tiles: the tail split at 17-64 rows on 128 SMs) and a narrower one ([2048 -> 2 x 6144],
    // 192 tiles: the plain and two-block decode tiles). The rows above 16 store only with SHARPLIGHT_FP8_DECODE_QSTORE=2 (run the class once
    // with it set to cover gemm_fp8_native.cu's store forms).
    [Theory]
    [InlineData(2560, 10240)]
    [InlineData(2048, 6144)]
    public void DecodeRowsStoreQuantizeFp8sRowsBitForBit(int k, int inner)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipUnless(device.EnabledFeatures.Contains(DeviceFeatures.NativeGemmFp8), "No hand-written FP8 GEMM on this device.");

        var random = new Random(2348);
        var x = new float[(long)MaxRows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var stored = Build(k, inner, exposeInner: false);
        var reference = Build(k, inner, exposeInner: true);
        using var storedModel = Compile(stored, device);
        using var referenceModel = Compile(reference, device);
        var launches = new List<string>();
        var referenceLaunches = new List<string>();
        int[] rowCounts = [9, 12, 16, 17, 24, 32, 33, 40, 48, 64];
        foreach (int rows in rowCounts)
        {
            var a = Run(storedModel, stored, x, rows, k, launches);
            var b = Run(referenceModel, reference, x, rows, k, referenceLaunches);
            int differing = 0;
            for (long i = 0; i < a.Length; i++)
            {
                if (BitConverter.SingleToUInt32Bits(a[i]) != BitConverter.SingleToUInt32Bits(b[i]))
                {
                    differing++;
                }
            }

            Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture, $"{differing} of {a.Length} outputs differ at {rows} rows"));
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Distinct()));
        // The rows that store (SHARPLIGHT_FP8_DECODE_QSTORE: unset / 1 gemm_fp8_decode.cu's 9-16, 2 every decode row, 0 none).
        int mode = Shaders.DiagnosticSwitches.Fp8DecodeStore ?? 1;
        int storeMax = mode <= 0 ? 0 : mode >= 2 ? MaxRows : 16;
        foreach (int rows in rowCounts)
        {
            // The pair's store launch ran and down's input was not quantized separately (the reference quantizes it).
            bool DownQuantize(string l) => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains($"[{inner}→{k}]", StringComparison.Ordinal)
                && l.Contains("quantize_fp8", StringComparison.Ordinal);
            bool Store(string l) => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains("e4m3 out", StringComparison.Ordinal);
            Assert.Contains(referenceLaunches, DownQuantize);
            if (rows <= storeMax)
            {
                Assert.Contains(launches, Store);
                Assert.DoesNotContain(launches, DownQuantize);
            }
            else
            {
                Assert.DoesNotContain(launches, Store);
                Assert.Contains(launches, DownQuantize);
            }
        }
    }

    private static ComputeGraph Build(int k, int inner, bool exposeInner)
    {
        var tg = new TG($"cuda-fp8-decode-store-{k}-{inner}-{exposeInner}");
        var fp8 = DataType.F8E4M3_B128;
        var input = tg.InF("x", TG.T, k);
        Value Weight(string name, int n, int kk, int seed) => tg.W(name, fp8, new Shape(n, kk), Rnd.WeightBytes(fp8, (long)n * kk, seed, 0.05f));
        var gate = tg.B.MatMul(input, Weight("wg", inner, k, 83));
        var up = tg.B.MatMul(input, Weight("wu", inner, k, 84));
        var h = tg.B.Mul(tg.B.Silu(gate), up);
        if (exposeInner)
        {
            tg.B.Output("h", h);
        }

        tg.B.Output("d", tg.B.MatMul(h, Weight("wd", k, inner, 85)));
        return tg.B.Build();
    }

    private static CompiledModel Compile(ComputeGraph graph, IComputeDevice device)
        => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = MaxRows, ContextLength = MaxRows },
            DeviceReserveBytes = 0,
        });

    private static float[] Run(CompiledModel model, ComputeGraph graph, float[] x, int rows, int k, List<string>? launches)
    {
        model.SetInput(graph.Inputs.Single(), MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        var cuda = model.Segments.OfType<CudaSegment>().ToArray();
        foreach (var segment in cuda)
        {
            segment.Profile = launches is not null;
            segment.ResetProfile();
        }

        model.Run(parameters);
        if (launches is not null)
        {
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }
        }

        var values = new float[(long)rows * k];
        model.GetOutput<float>("d", values);
        return values;
    }
}
