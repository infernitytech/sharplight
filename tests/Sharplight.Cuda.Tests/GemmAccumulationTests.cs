using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Accumulation error of the CUDA prompt GEMMs on long K (#1358). <c>mma.sync…f32.f16.f16.f32</c> does not round its f32 accumulation
/// to nearest, so a GEMM that sums a long K in one tensor-core accumulator errs linearly with K. The inputs make every product exact:
/// x ~ N(0, 2²) rounded to f16, bf16 weights in the f16 range (the f16 copy holds them exactly). The sums are exact in f64. The error of
/// an output is |y − exact| / Σ|x·w| (rms and max over the outputs; f32's unit roundoff is 6e-8).
/// </summary>
public sealed class GemmAccumulationTests
{
    /// <summary>
    /// The bf16 prompt products of the forms the device takes for the shape (the hand-written f16 GEMM, or gemm_cm2 with
    /// <c>native_gemm_f16</c> and <c>library_gemm</c> disabled) stay within a few f32 roundings of the exact sums. The diagnostic line
    /// prints both forms' errors and launches. <c>SHARPLIGHT_NATIVE_F16_CONFIG</c>, <c>SHARPLIGHT_STREAM_K=0</c> and
    /// <c>SHARPLIGHT_NATIVE_F16_MMA_ADD=1</c> pick the variants of the hand-written GEMM.
    /// </summary>
    [Theory]
    [InlineData(2048, 2048, 1024)]
    [InlineData(2048, 5120, 2048)]
    [InlineData(2048, 17408, 256)]
    [InlineData(2048, 4096, 4096)]
    [InlineData(2048, 2048, 128)]
    [InlineData(300, 5120, 4096)]
    public void F16PromptGemmAccumulationStaysNearTheExactSums(int rows, int k, int n)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");

        var (x, w) = ExactProductInputs(rows, k, n, 1358);
        // Every 8th row (all of them below 512 rows) against the exact sums: the f64 reference of the widest shape costs 4 G products.
        int stride = rows >= 512 ? 8 : 1;
        var (exact, magnitude) = ExactSums(x, w, rows, k, n, stride);

        var native = new List<string>();
        var nativeY = Run(provider.OpenDevice(info), x, w, rows, k, n, native);
        var generatedOptions = new DeviceOptions();
        generatedOptions.DisabledFeatures.UnionWith([DeviceFeatures.NativeGemmF16, DeviceFeatures.LibraryGemm]);
        var generated = new List<string>();
        var generatedY = Run(provider.OpenDevice(info, generatedOptions), x, w, rows, k, n, generated);

        var (nativeRms, nativeMax) = Errors(nativeY, exact, magnitude, n, stride);
        var (generatedRms, generatedMax) = Errors(generatedY, exact, magnitude, n, stride);
        static string Launch(List<string> launches) => string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal)));
        TestContext.Current.SendDiagnosticMessage(string.Create(CultureInfo.InvariantCulture,
            $"[{k} -> {n}] x {rows} rows: native rms {nativeRms:E3} max {nativeMax:E3} ({Launch(native)}); generated rms {generatedRms:E3} max {generatedMax:E3} ({Launch(generated)})"));

        Assert.Contains(native, l => l.Contains("native", StringComparison.Ordinal));
        // A few f32 roundings of the products' magnitude: rounding to nearest gives ~1e-8 rms, a whole K in one truncating
        // accumulator up to ~1.5e-7 (#1358).
        Assert.True(nativeRms < 5e-7 && nativeMax < 5e-6, $"native rms {nativeRms:E3} max {nativeMax:E3}");
        Assert.True(generatedRms < 5e-7 && generatedMax < 5e-6, $"generated rms {generatedRms:E3} max {generatedMax:E3}");
    }

    /// <summary>
    /// Inputs whose products x·w are exact in f32 / f64: x ~ N(0, 2²) rounded to f16 (row-major [rows, k]) and bf16 weights
    /// ~ N(0, 0.05²) truncated to bf16 and kept within f16's normal range ([n, k], as bf16 bits).
    /// </summary>
    internal static (float[] X, ushort[] W) ExactProductInputs(int rows, int k, int n, int seed)
    {
        var random = new Random(seed);
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
        var x = new float[(long)rows * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(Half)(2 * Normal());
        }

        var w = new ushort[(long)n * k];
        const float Smallest = 1.0f / 16384;
        for (long i = 0; i < w.Length; i++)
        {
            float v = (float)(0.05 * Normal());
            if (MathF.Abs(v) < Smallest)
            {
                v = v < 0 ? -Smallest : Smallest;
            }

            w[i] = (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);
        }

        return (x, w);
    }

    /// <summary>The exact sums of every <paramref name="stride"/>-th row (f64) and their Σ|x·w|.</summary>
    internal static (double[] Exact, double[] Magnitude) ExactSums(float[] x, ushort[] w, int rows, int k, int n, int stride)
    {
        var wf = new float[w.Length];
        for (long i = 0; i < w.Length; i++)
        {
            wf[i] = BitConverter.UInt32BitsToSingle((uint)w[i] << 16);
        }

        return ExactSums(x, wf, rows, k, n, stride);
    }

    /// <summary>The exact sums of every <paramref name="stride"/>-th row (f64) and their Σ|x·w| for weights <paramref name="wf"/> ([n, k]).</summary>
    internal static (double[] Exact, double[] Magnitude) ExactSums(float[] x, float[] wf, int rows, int k, int n, int stride)
    {
        int sampled = (rows + stride - 1) / stride;
        var exact = new double[(long)sampled * n];
        var magnitude = new double[exact.Length];
        Parallel.For(0, sampled * n, index =>
        {
            int r = index / n * stride, c = index % n;
            var xr = x.AsSpan(r * k, k);
            var wr = wf.AsSpan(c * k, k);
            double sum = 0, abs = 0;
            for (int i = 0; i < k; i++)
            {
                double p = (double)xr[i] * wr[i];
                sum += p;
                abs += Math.Abs(p);
            }

            exact[index] = sum;
            magnitude[index] = abs;
        });
        return (exact, magnitude);
    }

    /// <summary>Rms and max of |y − exact| / Σ|x·w| over the sampled rows.</summary>
    internal static (double Rms, double Max) Errors(float[] y, double[] exact, double[] magnitude, int n, int stride)
    {
        double squares = 0, max = 0;
        for (int index = 0; index < exact.Length; index++)
        {
            int r = index / n * stride, c = index % n;
            double e = Math.Abs(y[(long)r * n + c] - exact[index]) / Math.Max(magnitude[index], 1e-30);
            squares += e * e;
            max = Math.Max(max, e);
        }

        return (Math.Sqrt(squares / exact.Length), max);
    }

    /// <summary>y = x · Wᵀ on <paramref name="device"/> with bf16 weights; <paramref name="launches"/> gets the CUDA launches' profile labels.</summary>
    internal static float[] Run(IComputeDevice device, float[] x, ushort[] w, int rows, int k, int n, List<string> launches) =>
        Run(device, x, DataType.BF16, System.Runtime.InteropServices.MemoryMarshal.AsBytes(w.AsSpan()).ToArray(), rows, k, n, launches);

    /// <summary>y = x · Wᵀ on <paramref name="device"/> with weights of <paramref name="type"/> (<paramref name="bytes"/>, [n, k]).</summary>
    internal static float[] Run(IComputeDevice device, float[] x, DataType type, byte[] bytes, int rows, int k, int n, List<string> launches)
    {
        using (device)
        {
            var tg = new TG("cuda-gemm-accumulation");
            var input = tg.InF("x", TG.T, k);
            tg.B.Output("y", tg.B.MatMul(input, tg.W("w", type, new Shape((Dim)n, (Dim)k), bytes)));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = Math.Max(rows, 256), ContextLength = Math.Max(rows, 256) },
                DeviceReserveBytes = 0,
            });
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            // The first run compiles and warms up; the launch times are the least of the following runs'.
            model.Run(parameters);
            foreach (var segment in cuda)
            {
                segment.ResetProfile();
            }

            for (int run = 0; run < 10; run++)
            {
                model.Run(parameters);
            }

            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Key.Trim(' ', '|')} {p.Value.MinMs * 1000:F0} us"))));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var y = new float[(long)rows * n];
            model.GetOutput<float>("y", y);
            return y;
        }
    }
}
