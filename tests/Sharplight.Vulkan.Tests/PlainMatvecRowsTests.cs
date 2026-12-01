using Sharplight.Cuda;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Which small batches of block-scaled FP8 and bf16 matmuls plain CUDA compiles serve on the f32 matvec instead of the skinny GEMM (#509, #609):
/// FP8 2 rows on a large Blackwell GPU, up to 4 on a small one (bf16 there only), bounded by K; none without the block-scaled FP8 MMA (Ada) nor
/// for matmuls with a bias.
/// Lowers for the compute units of several GPUs without a device (NVRTC only).
/// </summary>
public sealed class PlainMatvecRowsTests
{
    [Theory]
    [InlineData(188, true, 4096, false, false, 2)]
    [InlineData(188, true, 4096, true, false, 2)]
    [InlineData(188, true, 5120, true, false, 1)]
    [InlineData(188, true, 5120, false, false, 2)]
    [InlineData(82, true, 4096, false, false, 4)]
    [InlineData(82, true, 12288, false, false, 4)]
    [InlineData(82, true, 17408, false, false, 2)]
    [InlineData(82, true, 4096, true, false, 4)]
    [InlineData(82, true, 5120, true, false, 4)]
    [InlineData(82, true, 6144, true, false, 1)]
    [InlineData(82, true, 4096, false, true, 1)]
    [InlineData(128, false, 4096, false, false, 1)]
    [InlineData(188, true, 4096, false, false, 1, true)]
    [InlineData(82, true, 4096, false, false, 4, true)]
    [InlineData(82, true, 12288, false, false, 4, true)]
    [InlineData(82, true, 17408, false, false, 2, true)]
    [InlineData(82, true, 5120, true, false, 4, true)]
    [InlineData(82, true, 6144, true, false, 1, true)]
    [InlineData(82, true, 4096, false, true, 1, true)]
    [InlineData(128, false, 4096, false, false, 1, true)]
    public void LastMatvecRowCount(int units, bool blackwell, int k, bool dual, bool bias, int expected, bool bf16 = false)
    {
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.Fp8MatvecRows is not null || Sharplight.Shaders.DiagnosticSwitches.HalfMatvecRows is not null
            || Sharplight.Shaders.DiagnosticSwitches.RowInvariantRows is not null, "the toggles force the rows");
        const int N = 4096;
        var translator = new NvrtcTranslator(blackwell ? 120 : 89);
        var tg = new TG();
        var x = tg.InF("x", TG.T, k);
        var type = bf16 ? DataType.BF16 : DataType.F8E4M3_B128;
        var y = tg.B.MatMul(x, tg.RandW("w", type, 0.03f, N, k));
        if (dual)
        {
            y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("w2", type, 0.03f, N, k)));
        }
        else if (bias)
        {
            y = tg.B.Add(y, tg.WF("b", Rnd.F(N, 3, 0.5f), N));
        }

        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps };
        if (blackwell)
        {
            features.Add(DeviceFeatures.BlockScaledFp8);
        }

        KernelProgram program;
        try
        {
            program = GraphLowerer.Lower(segment, new SlangCompiler(translator), new LoweringOptions
            {
                Target = ShaderTarget.Ptx,
                Features = features,
                MaxSharedMemory = 49152,
                ComputeUnits = units,
                Compile = new CompileOptions { MaxTokens = 8 },
            });
        }
        catch (DllNotFoundException e)
        {
            Assert.Skip(e.Message);
            return;
        }

        for (int rows = 1; rows <= 8; rows++)
        {
            var b = new Bindings(new Dictionary<string, long> { ["T"] = rows });
            var names = program.Launches.Where(l => l.Name.StartsWith("matmul", StringComparison.Ordinal) && !l.Name.Contains("x→", StringComparison.Ordinal)
                && l.Select(b) is not null).Select(l => l.Name).ToList();
            Assert.True(names.Any(n => n.Contains("skinny", StringComparison.Ordinal)) == rows > expected, $"{rows} rows: {string.Join(", ", names)}");
        }
    }
}
