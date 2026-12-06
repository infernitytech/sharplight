using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// f32 matmuls under strict precision on Metal 4 tensor operations (#1318): the split-f16 <c>gemm_sg</c> (<c>GEMM_TM</c> 2 with
/// <c>GEMM_SPLIT</c>, three <c>matmul2d</c> products per K step) must stay as accurate as the f32 SIMT GEMM it replaces. Both run on the
/// same inputs (the SIMT GEMM on the device opened without <see cref="DeviceFeatures.MatrixTensorOps"/>) and are compared with a float64
/// product; rows of x and of W span 2^-12 to 2^12 (the split's row scales). Cases: no K split, split-K partials and their reduction,
/// partial token and column tiles, a fused epilogue (bias and GELU in the store), and the 9-16 rows the f32 few-row kernel keeps.
/// f16 / bf16 weights under full precision (#999) take the two-product form on the whole weights (<c>SPLIT_W16</c>); their reference
/// is the product with the stored (rounded) weights, and their W rows span 2^-4 to 2^4 (f16 holds a bf16 weight exactly from 2^-17).
/// Under fast precision (#1758) f32 weights take the single-product form (<c>SPLIT_PARTS</c> 1: the weights' scaled hi parts times
/// the row-scaled f16 x); its reference is the 8x8-fragment fast form it replaced (gemm_cm2 <c>GEMM_FRAG8</c>, the same products).
/// </summary>
public sealed class SplitHalfTensorOpsGemmTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(2048, 256, 2560, false)]  // Gemma 4 E4B's per-layer-embedding gate
    [InlineData(512, 2560, 256, false)]   // its projection
    [InlineData(64, 2560, 256, false)]    // few token tiles: K split
    [InlineData(200, 200, 1024, false)]   // partial token and column tiles
    [InlineData(300, 512, 1024, true)]    // epilogue in the store
    [InlineData(40, 2560, 256, false)]    // a decode batch above the few-row kernel
    [InlineData(12, 512, 1024, true)]     // the few-row f32 kernel's rows (9-16) with the epilogue as its own launch
    [InlineData(2048, 256, 2560, false, "f16")]  // whole f16 weights under full precision: two products
    [InlineData(64, 2560, 256, false, "f16")]    // their K split
    [InlineData(200, 200, 1024, true, "f16")]    // partial tiles and the epilogue
    [InlineData(300, 512, 1024, false, "bf16")]  // bf16 weights, staged as f16
    [InlineData(40, 2560, 256, true, "bf16")]
    [InlineData(197, 3072, 768, true, "f32", true)]   // fast precision (#1758): one scaled f16 product; ViT-B/16's fc1 at batch 1
    [InlineData(197, 768, 3072, false, "f32", true)]  // its fc2: K split
    [InlineData(40, 2560, 256, false, "f32", true)]
    public void SplitHalfTensorOpsGemmIsAsAccurateAsTheSimtGemm(int t, int n, int k, bool epilogue, string weights = "f32", bool fast = false)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_SPLIT_TM") == "0", "SHARPLIGHT_GEMM_SPLIT_TM=0 disables the form.");

        var type = DataType.Get(weights);
        var x = Ranged(t, k, 11);
        var w = type == DataType.F32 ? Ranged(n, k, 12) : Ranged(n, k, 12, 4);
        var stored = Stored(w, type);
        var bias = Rnd.F(n, 13);
        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var simt = Run(provider.OpenDevice(info, simdgroup), x, stored, type, bias, t, n, k, epilogue, fast, out var simtSources);
        var split = Run(provider.OpenDevice(info), x, stored, type, bias, t, n, k, epilogue, fast, out var splitSources);

        // Fast precision's single product is one tensor operation per K step, the full forms' two or three.
        int products = fast ? 1 : 2;
        Assert.DoesNotContain(simtSources, source => IsSplitTensorOpsGemm(source, products));
        Assert.Contains(splitSources, source => IsSplitTensorOpsGemm(source, products));
        // Three products read the host-split W parts; two read the stored f16 / bf16 weights.
        Assert.Equal(type == DataType.F32, splitSources.Any(source => source.Contains("sg_load_w_split", StringComparison.Ordinal)));

        var reference = new double[(long)t * n];
        for (int r = 0; r < t; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double sum = 0;
                for (int i = 0; i < k; i++)
                {
                    sum += (double)x[(long)r * k + i] * Weight(stored, type, (long)c * k + i);
                }

                reference[(long)r * n + c] = epilogue ? Gelu(sum + bias[c]) : sum;
            }
        }

        // Relative RMS per row (rows differ in scale by up to 2^24), averaged over the rows.
        double simtError = RowError(simt, reference, t, n), splitError = RowError(split, reference, t, n);
        output.WriteLine($"{weights}{(fast ? " fast" : "")} T={t} [{k}->{n}]{(epilogue ? " +epilogue" : "")}: relative error split-f16 {splitError:E2}, "
                         + $"{(fast ? "8x8-fragment fast form" : "f32 SIMT")} {simtError:E2}");
        Assert.True(splitError <= 2 * simtError + 1e-7, $"split-f16 tensor-op GEMM relative error {splitError:E2}, reference GEMM {simtError:E2}");
    }

    private static bool IsSplitTensorOpsGemm(string source, int products)
        => source.Contains("gemm_sg", StringComparison.Ordinal) && MetalTensorOps.Uses(source)
           && Regex.Matches(source, @"\bsl_tm2_step<").Count >= products;

    /// <summary>The weights as stored: f32 as they are, f16 / bf16 rounded (round to nearest even), as raw bytes.</summary>
    private static byte[] Stored(float[] w, DataType type)
    {
        if (type == DataType.F32)
        {
            return MemoryMarshal.AsBytes(w.AsSpan()).ToArray();
        }

        var bytes = new byte[w.Length * 2];
        var halves = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < w.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(w[i]);
            halves[i] = type == DataType.F16 ? BitConverter.HalfToUInt16Bits((Half)w[i]) : (ushort)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        return bytes;
    }

    /// <summary>Weight <paramref name="i"/> of the stored bytes.</summary>
    private static double Weight(byte[] stored, DataType type, long i)
    {
        if (type == DataType.F32)
        {
            return MemoryMarshal.Cast<byte, float>(stored.AsSpan())[(int)i];
        }

        ushort bits = MemoryMarshal.Cast<byte, ushort>(stored.AsSpan())[(int)i];
        return type == DataType.F16 ? (double)BitConverter.UInt16BitsToHalf(bits) : BitConverter.Int32BitsToSingle(bits << 16);
    }

    private static double Gelu(double v) => 0.5 * v * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));

    /// <summary>Uniform values in [-1, 1) with each row scaled by a power of two from 2^-<paramref name="range"/> to 2^<paramref name="range"/>.</summary>
    private static float[] Ranged(int rows, int k, int seed, int range = 12)
    {
        var data = Rnd.F((long)rows * k, seed);
        for (int r = 0; r < rows; r++)
        {
            float scale = MathF.Pow(2, (r * 7 % (2 * range + 1)) - range);
            for (int i = 0; i < k; i++)
            {
                data[(long)r * k + i] *= scale;
            }
        }

        return data;
    }

    private static double RowError(float[] actual, double[] reference, int t, int n)
    {
        double total = 0;
        for (int r = 0; r < t; r++)
        {
            double diff = 0, norm = 0;
            for (int c = 0; c < n; c++)
            {
                double e = reference[(long)r * n + c];
                double d = actual[(long)r * n + c] - e;
                Assert.False(double.IsNaN(d), $"row {r} column {c}: {actual[(long)r * n + c]} vs {e}");
                diff += d * d;
                norm += e * e;
            }

            total += Math.Sqrt(diff / norm);
        }

        return total / t;
    }

    private static float[] Run(IComputeDevice device, float[] x, byte[] w, DataType type, float[] bias, int t, int n, int k, bool epilogue, bool fast, out List<string> sources)
    {
        using (device)
        {
            var tg = new TG("metal-split-tm");
            var xv = tg.InF("x", TG.T, k);
            var y = tg.B.MatMul(xv, tg.W("w", type, new Shape(n, k), w));
            if (epilogue)
            {
                y = tg.B.Unary("GeluTanh", tg.B.Add(y, tg.WF("b", bias, n)));
            }

            tg.B.Output("y", y);
            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = t, ContextLength = 256, MatrixPrecision = fast ? MatrixPrecision.Fast : type == DataType.F32 ? MatrixPrecision.Strict : MatrixPrecision.Full },
                DeviceReserveBytes = 0,
            });
            model.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = t;
            model.Run(parameters);
            var result = new float[(long)t * n];
            model.GetOutput<float>("y", result);
            sources = [.. compiled];
            return result;
        }
    }
}
