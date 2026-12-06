using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// #1728: the long-K down projection of an int8 encoder at batch 1 ([3072 → 768] at 197 rows: 12 blocks of 128-row tiles on 128 SMs)
/// runs the hand-written int8 MMA GEMM on 64-row token tiles, while the same shape with float activations (a Q8_0 LLM GEMM) keeps 128-row
/// tiles above K = 1024, and a batch whose 128-row grid needs a wave or more keeps them too. Lowered for CUDA (GeForce Ada, 128 SMs) through
/// NVRTC without a device; the token tiles are grid x of the selected launch variant.
/// </summary>
public sealed class IntegerProductTileRowsCodeTests
{
    private const int K = 3072;
    private const int N = 768;
    private const int Tokens = 197;

    [Theory]
    [InlineData(true, 1, 4)]
    [InlineData(true, 8, 13)]
    [InlineData(true, 64, 99)]
    [InlineData(false, 1, 2)]
    public void LongReductionTileRows(bool integer, int batch, int tokenTiles)
    {
        Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.NativeMmqTileRows is not null || Sharplight.Shaders.DiagnosticSwitches.NativeMmqMinRows is not null
                        || Sharplight.Shaders.DiagnosticSwitches.MmqMinRows is not null || Sharplight.Shaders.DiagnosticSwitches.MmqFormats is not null, "an int8 GEMM switch is set");
        const int ComputeCapability = 89;
        var tg = new TG();
        var b = tg.B;
        var x = tg.InF("x", Dim.Sym("N"), Tokens, K);
        var codes = Rnd.F((long)N * K, 1728, 127f);
        var weights = new float[codes.Length];
        for (int r = 0; r < N; r++)
        {
            float rowScale = 0.0005f * (1 + (r % 7));
            for (int c = 0; c < K; c++)
            {
                weights[r * K + c] = MathF.Round(codes[r * K + c]) * rowScale;
            }
        }

        Value input = x;
        if (integer)
        {
            var scale = b.Constant("in_scale", DataType.F32, new Shape([(Dim)1]), BitConverter.GetBytes(0.02f));
            input = b.Mul(b.Emit1("Clip", [b.Emit1("Round", [b.Binary("Div", x, scale)])], Attributes.From(("min", -128f), ("max", 127f))), scale);
        }

        var w = integer ? tg.WF("w", weights, N, K) : tg.RandW("w", DataType.Q8_0, 0.05f, N, K);
        b.Output("y", b.MatMul(input, w));
        var graph = GraphOptimizer.Default.Optimize(b.Build()).Graph;
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [.. graph.Inputs], Outputs = [.. graph.Outputs.Values], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(new NvrtcTranslator(ComputeCapability)), new LoweringOptions
        {
            Target = ShaderTarget.Ptx,
            Features = DeviceFeatures.Effective(CudaDeviceProperties.FeaturesFor(ComputeCapability)),
            MaxSharedMemory = 101376,
            ComputeUnits = 128,
            Compile = new CompileOptions
            {
                MaxTokens = 64 * Tokens, MatrixPrecision = MatrixPrecision.Fast, SymbolBounds = new Dictionary<string, long> { ["N"] = 64 },
            },
        });

        string all = string.Join("; ", program.Launches.Select(l => l.Name));
        var gemm = Assert.Single(program.Launches, l => l.Name.Contains("native mmq", StringComparison.Ordinal));
        var bindings = new Bindings(new Dictionary<string, long> { ["N"] = batch });
        var variant = gemm.Select(bindings);
        Assert.True(variant is not null, all);
        Assert.Equal("gemm_mmq_native", variant.Kernel.EntryPoint);
        Assert.Equal((uint)tokenTiles, variant.Grid(bindings).X);
    }
}
