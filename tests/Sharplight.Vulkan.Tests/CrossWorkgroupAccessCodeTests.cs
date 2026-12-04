using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// Kernels whose workgroups hand partial sums to the last workgroup of a tile (#433, #445) or of a block (the int-dot matvec's q8_1 rows, #1173) make those accesses coherent in SPIR-V
/// (common.slang <c>XWG_LOAD</c> / <c>XWG_STORE</c>, <see cref="SlangCompiler.VulkanMemoryModelMacro"/>): plain loads may read stale L1
/// lines. Without a device.
/// </summary>
public sealed class CrossWorkgroupAccessCodeTests
{
    private const uint MakePointerAvailable = 0x8, MakePointerVisible = 0x10;

    private const string Gemm = "SG=32 WFMT=108 K=1536 N=1024 X_STRIDE=1536 Y_STRIDE=1024 ROW_BYTES=1632ull X_F16=1 X_RS=196608ull "
        + "WARPS_M=2 WARPS_N=4 FRAG_M=1 FRAG_N=2 GBK=64 SPLITK=4 SPLITK_FUSED=1";

    [Theory]
    [InlineData("gemm_kq.slang", "gemm_kq", "SG=32 K=2048 N=4096 Y_STRIDE=4096 KQ_FMT=4 KQ_BM=16 KQ_SPLIT=4")]
    [InlineData("gemm_kq.slang", "gemm_kq", "SG=32 K=2048 N=4090 Y_STRIDE=4090 KQ_FMT=6 KQ_BM=32 KQ_SPLIT=2 H_BIAS=1")]
    [InlineData("matmul.slang", "gemm_cm2", Gemm)]
    [InlineData("mmvq.slang", "mmvq", "SG=32 WFMT=8 K=4096 N=12288 Y_STRIDE=12288 ROW_BYTES=4352ull MQ_COLS=1 MQ_ROWS=1 MQ_SG=4 KERNEL_MMVQ=1 MQ_Y8=1")]
    [InlineData("mmvq.slang", "mmvq", "SG=32 WFMT=12 K=4096 N=12288 Y_STRIDE=12288 ROW_BYTES=2304ull MQ_COLS=1 MQ_ROWS=1 MQ_SG=1 KERNEL_MMVQ=1 MQ_Y8=1")]
    public void PartialsAreCoherent(string file, string entry, string form)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string item in form.Split(' ', StringSplitOptions.RemoveEmptyEntries))
        {
            string[] kv = item.Split('=');
            macros[kv[0]] = kv[1];
        }

        macros[SlangCompiler.VulkanMemoryModelMacro] = "1";
        var (visible, available, matrix) = CoherentAccesses(compiler.CompileLibrary(file, entry, ShaderTarget.SpirV, macros, null, TestContext.Current.CancellationToken).Code);
        Assert.True(visible > 0, $"{entry}: no coherent loads");
        Assert.True(available > 0, $"{entry}: no coherent stores");
        Assert.True(matrix > 0 == (entry == "gemm_cm2"), $"{entry}: {matrix} coherent matrix stores");
    }

    /// <summary>The K-quant decode GEMM splits K on 188 compute units, and does not where workgroups cannot hand over their sums.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void KQuantSplitNeedsCrossWorkgroupFences(bool fences)
    {
        const int K = 1024, N = 1024;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var y = tg.B.MatMul(x, tg.RandW("w", DataType.Q4_K, 0.03f, N, K));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 188,
            CrossWorkgroupFences = fences,
            Compile = new CompileOptions { MaxTokens = 64 },
        });
        var b = new Bindings(new Dictionary<string, long> { ["T"] = 32 });
        var gemm = Assert.Single(program.Launches, l => l.Name.Contains("native kquant decode", StringComparison.Ordinal) && l.Select(b) is not null);
        Assert.Equal(fences, gemm.Select(b)!.Grid(b).Z > 1);
    }

    /// <summary>
    /// The dual gate / up int-dot matvec writes the q8_1 rows of its single-row output for the down projection (#1173): one quantize
    /// launch at single rows instead of two, and none of its own where workgroups cannot hand over their values.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DualIntDotWritesDownProjectionRows(bool fences)
    {
        const int K = 1024, N = 4096;
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var g = tg.B.MatMul(x, tg.RandW("wg", DataType.Q4_K, 0.03f, N, K));
        var u = tg.B.MatMul(x, tg.RandW("wu", DataType.Q4_K, 0.03f, N, K));
        var y = tg.B.MatMul(tg.B.Mul(tg.B.Silu(g), u), tg.RandW("wd", DataType.Q4_K, 0.03f, K, N));
        tg.B.Output("y", y);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.IntDot },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            CrossWorkgroupFences = fences,
            Compile = new CompileOptions { MaxTokens = 64 },
        });
        var one = new Bindings(new Dictionary<string, long> { ["T"] = 1 });
        var two = new Bindings(new Dictionary<string, long> { ["T"] = 2 });
        int Quantizes(Bindings b) => program.Launches.Count(l => l.Name.EndsWith("x→q8", StringComparison.Ordinal) && l.Select(b) is not null);
        Assert.Equal(fences, program.Launches.Any(l => l.Name.EndsWith("int-dot +q8", StringComparison.Ordinal) && l.Select(one) is not null));
        Assert.Equal(fences ? 1 : 2, Quantizes(one));
        Assert.Equal(2, Quantizes(two));
    }

    /// <summary>Loads that make the data visible, stores that make it available, and cooperative-matrix stores that do.</summary>
    private static (int Visible, int Available, int MatrixAvailable) CoherentAccesses(byte[] spirv)
    {
        const uint OpLoad = 61, OpStore = 62, OpCooperativeMatrixStoreKhr = 4458;
        var words = new uint[spirv.Length / 4];
        Buffer.BlockCopy(spirv, 0, words, 0, words.Length * 4);
        int visible = 0, available = 0, matrix = 0;
        for (int i = 5; i < words.Length && words[i] >> 16 != 0; i += (int)(words[i] >> 16))
        {
            uint op = words[i] & 0xFFFF, count = words[i] >> 16;
            if (op == OpLoad && count > 4 && (words[i + 4] & MakePointerVisible) != 0)
            {
                visible++;
            }
            else if (op == OpStore && count > 3 && (words[i + 3] & MakePointerAvailable) != 0)
            {
                available++;
            }
            else if (op == OpCooperativeMatrixStoreKhr && count > 5 && (words[i + 5] & MakePointerAvailable) != 0)
            {
                matrix++;
            }
        }

        return (visible, available, matrix);
    }
}
