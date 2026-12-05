using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// Accumulation error of the sm_120 block-scaled prompt GEMMs on long K (#1361, the #1358 measurement for <c>gemm_fp4_native.cu</c>'s
/// <c>kind::mxf4nvf4</c> MMA and <c>gemm_fp8_tma.cu</c>'s <c>kind::mxf8f6f4</c> MMA). Weights and activations are E2M1 / E4M3 codes with
/// power-of-two scales that the activation quantizers (<c>quantize_fp4</c>, <c>quantize_fp8</c> with <c>E4M3_UE8M0</c>) and the weight
/// repacks keep exactly, so x and W are what the GEMM multiplies and every product is exact. The sums are exact in f64. The error of an
/// output is |y − exact| / Σ|x·w| (rms and max over every 8th row; f32's unit roundoff is 6e-8), as in <see cref="GemmAccumulationTests"/>.
/// </summary>
public sealed class BlockScaledGemmAccumulationTests
{
    /// <summary>The E2M1 magnitudes by code (bit 3 is the sign).</summary>
    private static readonly float[] s_e2m1 = [0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f];

    /// <summary>
    /// NVFP4 weights against FP4 activations on the block-scaled FP4 GEMM: within a few f32 roundings of the exact sums. The diagnostic
    /// line prints the errors and launches.
    /// </summary>
    [Theory]
    [InlineData(2048, 5120, 17408)]
    [InlineData(2048, 17408, 5120)]
    [InlineData(2048, 2048, 2048)]
    [InlineData(2048, 2048, 128)]
    public void Nvfp4PromptGemmAccumulationStaysNearTheExactSums(int rows, int k, int n)
    {
        var (provider, info) = Device(DeviceFeatures.BlockScaledFp4, "The GPU has no block-scaled FP4 MMA (compute capability 12.x).");
        var x = ExactFp4Activations(rows, k, 1361);
        var (bytes, w) = Nvfp4Weights(n, k, 1362);
        Check("nvfp4", provider, info, x, DataType.NVFP4, bytes, w, rows, k, n, "fp4");
    }

    /// <summary>
    /// Block-scaled E4M3 weights (128-value blocks, power-of-two scales) against E4M3 activations on the block-scaled FP8 GEMM
    /// (<c>F8N_BLOCK_SCALED</c>, the default where the device has <c>block_scaled_fp8</c>).
    /// </summary>
    [Theory]
    [InlineData(2048, 5120, 17408)]
    [InlineData(2048, 17408, 5120)]
    [InlineData(2048, 2048, 2048)]
    [InlineData(2048, 2048, 128)]
    public void BlockScaledFp8PromptGemmAccumulationStaysNearTheExactSums(int rows, int k, int n)
    {
        var (provider, info) = Device(DeviceFeatures.BlockScaledFp8, "The GPU has no block-scaled FP8 MMA (compute capability 12.x).");
        var x = ExactFp8Values(rows, k, 1363, 0);
        var (bytes, w) = Fp8B128Weights(n, k, 1364);
        Check("fp8 block-scaled", provider, info, x, DataType.F8E4M3_B128, bytes, w, rows, k, n, "fp8");
    }

    private static (CudaProvider Provider, DeviceInfo Info) Device(string feature, string reason)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(feature), reason);
        return (provider, info);
    }

    private static void Check(string what, CudaProvider provider, DeviceInfo info, float[] x, DataType type, byte[] bytes, float[] w,
        int rows, int k, int n, string kernel)
    {
        const int Stride = 8;
        var (exact, magnitude) = GemmAccumulationTests.ExactSums(x, w, rows, k, n, Stride);
        var launches = new List<string>();
        var y = GemmAccumulationTests.Run(provider.OpenDevice(info), x, type, bytes, rows, k, n, launches);
        var (rms, max) = GemmAccumulationTests.Errors(y, exact, magnitude, n, Stride);
        TestContext.Current.SendDiagnosticMessage(string.Create(CultureInfo.InvariantCulture,
            $"{what} [{k} -> {n}] x {rows} rows: rms {rms:E3} max {max:E3} ({string.Join(" | ", launches)})"));

        Assert.Contains(launches, l => l.Contains(kernel, StringComparison.Ordinal));
        // A few f32 roundings of the products' magnitude, the bound of GemmAccumulationTests (#1358: a whole K in one truncating
        // f16 MMA accumulator up to ~3e-7 at K = 17,408).
        Assert.True(rms < 5e-7 && max < 5e-6, $"{what}: rms {rms:E3} max {max:E3}");
    }

    /// <summary>
    /// Activations ([rows, k]) that <c>quantize_fp4</c> keeps exactly: in each 16-value group E2M1 values times a power of two
    /// 2^-j (j &lt; 12), the group's largest value ±6 · 2^-j, and the row's first group at 2^0 (the row maximum 6, so the row's global
    /// scale makes each group's E4M3 scale 448 · 2^-j and its multiplier 2^-j).
    /// </summary>
    internal static float[] ExactFp4Activations(int rows, int k, int seed)
    {
        var x = new float[(long)rows * k];
        Parallel.For(0, rows, r =>
        {
            var rng = new Random(seed + r * 7919);
            for (int g = 0; g < k / 16; g++)
            {
                float scale = MathF.ScaleB(1f, g == 0 ? 0 : -rng.Next(12));
                int peak = rng.Next(16);
                for (int i = 0; i < 16; i++)
                {
                    float m = i == peak ? 6f : s_e2m1[rng.Next(8)];
                    x[(long)r * k + g * 16 + i] = (rng.Next(2) == 0 ? m : -m) * scale;
                }
            }
        });
        return x;
    }

    /// <summary>
    /// NVFP4 weights ([n, k]) from N(0, 1) times 2^(2 - j) (j &lt; 8) per 16-value sub-block, so that, with the activations' scale
    /// spread, the sums need more than f32's 24 bits (with fewer distinct scales every partial sum is exact in f32 and no accumulation
    /// error shows). Each sub-block gets the power-of-two UE4M3 scale 2^ceil(log2(amax / 6)) and the
    /// nearest E2M1 codes. Returns the blocks ({ u8 d[4]; u8 qs[32] } per 64 values, low nibbles first) and their values.
    /// </summary>
    internal static (byte[] Bytes, float[] Values) Nvfp4Weights(int n, int k, int seed)
    {
        var bytes = new byte[(long)n * k / 64 * 36];
        var values = new float[(long)n * k];
        Parallel.For(0, n, row =>
        {
            var rng = new Random(seed + row * 7919);
            Span<float> v = stackalloc float[16];
            for (int s = 0; s < k / 16; s++)
            {
                float amax = 0, magnitude = MathF.ScaleB(1f, 2 - rng.Next(8));
                for (int i = 0; i < 16; i++)
                {
                    v[i] = (float)Normal(rng) * magnitude;
                    amax = Math.Max(amax, MathF.Abs(v[i]));
                }

                int e = Math.Clamp((int)Math.Ceiling(Math.Log2(Math.Max(amax, 1e-6) / 6)), -6, 8);
                float scale = MathF.ScaleB(1f, e);
                long block = ((long)row * k + s * 16) / 64 * 36;
                int sub = s % 4;
                bytes[block + sub] = (byte)((e + 7) << 3);
                for (int i = 0; i < 16; i++)
                {
                    int code = NearestE2m1(MathF.Abs(v[i]) / scale) | (v[i] < 0 ? 8 : 0);
                    values[(long)row * k + s * 16 + i] = ((code & 8) != 0 ? -1 : 1) * s_e2m1[code & 7] * scale;
                    long q = block + 4 + 8 * sub + (i & 7);
                    bytes[q] |= (byte)(i < 8 ? code : code << 4);
                }
            }
        });
        return (bytes, values);
    }

    /// <summary>
    /// Values ([rows, k]) that power-of-two scales per 128 represent exactly: E4M3 values of N(0, 112²) (saturating at 448) times
    /// 2^-(shift + j) (j &lt; 5) per 128-value block, one value of each block at ±448 · 2^-(shift + j). <c>quantize_fp8</c> with
    /// <c>E4M3_UE8M0</c> gives such a block the scale 2^-(shift + j) and the codes back.
    /// </summary>
    internal static float[] ExactFp8Values(int rows, int k, int seed, int shift)
    {
        var x = new float[(long)rows * k];
        Parallel.For(0, rows, r =>
        {
            var rng = new Random(seed + r * 7919);
            for (int b = 0; b < k / 128; b++)
            {
                float scale = MathF.ScaleB(1f, -shift - rng.Next(5));
                int peak = rng.Next(128);
                for (int i = 0; i < 128; i++)
                {
                    float v = i == peak ? (rng.Next(2) == 0 ? 448f : -448f) : Math.Clamp((float)(112 * Normal(rng)), -448f, 448f);
                    x[(long)r * k + b * 128 + i] = Fp8PowerOfTwoScales.Value(Fp8PowerOfTwoScales.Code(v)) * scale;
                }
            }
        });
        return x;
    }

    /// <summary>
    /// <see cref="DataType.F8E4M3_B128"/> weights ([n, k]) of <see cref="ExactFp8Values"/>' form with scales 2^-(6 + j): the load-time
    /// requantization to power-of-two scales (<see cref="WeightRepack.Fp8B128GroupedUe8m0"/>) keeps every block. Returns the blocks
    /// ({ f32 d; u8 q[128] }) and their values.
    /// </summary>
    internal static (byte[] Bytes, float[] Values) Fp8B128Weights(int n, int k, int seed)
    {
        var values = ExactFp8Values(n, k, seed, 6);
        var bytes = new byte[(long)n * k / 128 * 132];
        Parallel.For(0, n, row =>
        {
            for (int b = 0; b < k / 128; b++)
            {
                long at = (long)row * k + b * 128;
                float amax = 0;
                for (int i = 0; i < 128; i++)
                {
                    amax = Math.Max(amax, MathF.Abs(values[at + i]));
                }

                float scale = amax / 448f;
                long block = at / 128 * 132;
                System.Runtime.InteropServices.MemoryMarshal.Write(bytes.AsSpan().Slice((int)block, 4), in scale);
                for (int i = 0; i < 128; i++)
                {
                    bytes[block + 4 + i] = Fp8PowerOfTwoScales.Code(values[at + i] / scale);
                }
            }
        });
        return (bytes, values);
    }

    private static int NearestE2m1(float a)
    {
        int best = 0;
        for (int c = 1; c < 8; c++)
        {
            if (Math.Abs(s_e2m1[c] - a) < Math.Abs(s_e2m1[best] - a))
            {
                best = c;
            }
        }

        return best;
    }

    private static double Normal(Random random) => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
}
