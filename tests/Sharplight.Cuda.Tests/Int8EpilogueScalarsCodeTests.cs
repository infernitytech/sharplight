using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1740: the store epilogue of the hand-written int8 MMA GEMM (#1692) takes a static int8 QDQ product's one-element scales (and
/// <c>div_rc</c>'s reciprocal of the output scale) as float kernel arguments, not as source literals, so two layers that differ only
/// in their scales compile to the same kernels (one NVRTC compile per variant for all of an encoder's layers). Lowered for CUDA through
/// NVRTC without a device.
/// </summary>
public sealed class Int8EpilogueScalarsCodeTests
{
    private const int K = 256;
    private const int N = 384;

    [Fact]
    public void LayersDifferingInTheirScalesShareTheGemmKernels()
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.NativeMmqEpilogue, "SHARPLIGHT_NATIVE_MMQ_EPILOGUE=0");
        const int ComputeCapability = 120;
        var tg = new TG();
        var b = tg.B;
        Value Constant(string name, float[] data, params long[] dims)
            => b.Constant(name, DataType.F32, new Shape([.. dims.Select(d => (Dim)d)]), System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()).ToArray());
        Value Qdq(Value v, string name, float s)
        {
            var scale = Constant(name, [s], 1);
            return b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", v, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        // Two layers of the same shape: x → QDQ → int8 product → output QDQ → + bias → GELU, each with its own scales, weights and bias.
        float[] inputScales = [0.02f, 0.03f];
        float[] outputScales = [0.05f, 0.08f];
        for (int layer = 0; layer < 2; layer++)
        {
            var x = tg.InF("x" + layer, 8, 197, K);
            var codes = Rnd.F((long)N * K, 1740 + layer, 127f);
            var weights = new float[codes.Length];
            for (int r = 0; r < N; r++)
            {
                float rowScale = 0.0005f * (1 + ((r + layer) % 7));
                for (int c = 0; c < K; c++)
                {
                    weights[r * K + c] = MathF.Round(codes[r * K + c]) * rowScale;
                }
            }

            var y = b.MatMul(Qdq(x, $"in{layer}", inputScales[layer]), tg.WF("w" + layer, weights, N, K));
            y = Qdq(y, $"out{layer}", outputScales[layer]);
            y = b.Emit1("Gelu", [b.Add(y, Constant("bias" + layer, Rnd.F(N, 7 + layer, 0.5f), N))]);
            b.Output("y" + layer, y);
        }

        var graph = GraphOptimizer.Default.Optimize(b.Build()).Graph;
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(ComputeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(ComputeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = 170,
            Compile = new CompileOptions { MaxTokens = 2048, MatrixPrecision = MatrixPrecision.Fast },
        });

        string all = string.Join("; ", program.Launches.Select(l => l.Name));
        var gemms = program.Launches.Where(l => l.Name.Contains("native mmq", StringComparison.Ordinal) && l.Name.Contains("fused[", StringComparison.Ordinal)).ToList();
        Assert.True(gemms.Count == 2, all);
        KernelLaunch.WaitForKernels(gemms, TestContext.Current.CancellationToken);
        var keys = gemms.Select(l => string.Join("|", l.Variants.Select(v => v.Kernel.CacheKey))).ToList();
        Assert.Equal(keys[0], keys[1]);

        // The scales travel as arguments: the input scale · row scales, the output scale and its reciprocal, different per layer.
        var scalars = gemms.Select(l => l.Args.OfType<FloatArg>().Select(f => f.Value).ToArray()).ToList();
        Assert.Equal(scalars[0].Length, scalars[1].Length);
        Assert.NotEmpty(scalars[0]);
        Assert.NotEqual(scalars[0], scalars[1]);
        Assert.Contains(0.05f, scalars[0]);
        Assert.Contains(1f / 0.05f, scalars[0]);
        Assert.Contains(0.08f, scalars[1]);
        Assert.Contains(1f / 0.08f, scalars[1]);
    }
}
