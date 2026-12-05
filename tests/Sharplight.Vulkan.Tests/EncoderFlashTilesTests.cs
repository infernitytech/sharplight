using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The launches of bidirectional encoder attention on <c>fe</c>'s register softmax (#1693): 64-query blocks with 32-key tiles, and no key
/// ranges (so no <c>combine</c> pass) where the blocks already give every compute unit a workgroup or the keys are short. Before, ViT-B/16
/// at batch 8 (197 keys) split each block's keys three ways and the combine took almost as long as the attention. Lowers for an
/// NVIDIA-like device (MMA fragment layout, 170 compute units) without a device.
/// </summary>
public sealed class EncoderFlashTilesTests
{
    /// <summary>ViT-B/16 and DINOv2-L at batch 1 and 8: one <c>fe</c> launch, grid (heads, 64-query blocks, sequences).</summary>
    [Theory]
    [InlineData(8, 197, 12)]
    [InlineData(1, 197, 12)]
    [InlineData(8, 257, 16)]
    [InlineData(1, 257, 16)]
    public void ShortKeysTakeOnePass(int batch, int tokens, int heads)
    {
        SkipUnlessDefaults();
        var (program, q) = Lower(batch, tokens, tokens, heads);
        var b = new Bindings(new Dictionary<string, long> { [q] = (long)batch * tokens });
        var launches = Attention(program, b);
        Assert.True(launches.Select(l => l.Kernel.EntryPoint).SequenceEqual(["fe"]), string.Join(", ", launches.Select(l => l.Kernel.EntryPoint)));
        var grid = launches[0].Grid(b);
        Assert.Equal(((uint)heads, (uint)((tokens + 63) / 64), (uint)batch), (grid.X, grid.Y, grid.Z));
    }

    /// <summary>Cross attention of few query blocks over many keys still splits them (here 4 heads x 2 blocks over 4,096 keys: 8 ranges).</summary>
    [Fact]
    public void FewBlocksOverLongKeysSplit()
    {
        SkipUnlessDefaults();
        var (program, q) = Lower(1, 128, 4096, 4);
        var b = new Bindings(new Dictionary<string, long> { [q] = 128 });
        var launches = Attention(program, b);
        Assert.True(launches.Select(l => l.Kernel.EntryPoint).SequenceEqual(["fe", "combine"]), string.Join(", ", launches.Select(l => l.Kernel.EntryPoint)));
        var grid = launches[0].Grid(b);
        Assert.Equal((4u, 2u, 8u), (grid.X, grid.Y, grid.Z));
    }

    private static void SkipUnlessDefaults()
        => Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionEncoderFlash && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmax && Sharplight.Shaders.DiagnosticSwitches.AttentionEncoderTiles
            && Sharplight.Shaders.DiagnosticSwitches.AttentionFlashKeySplit && Sharplight.Shaders.DiagnosticSwitches.AttentionRegisterSoftmaxRows >= 64 && Sharplight.Shaders.DiagnosticSwitches.AttentionExtraMacros.Count == 0,
            "attention toggles change the kernel choice");

    private static List<KernelVariant> Attention(KernelProgram program, Bindings b)
        => [.. program.Launches.Where(l => l.Name.StartsWith("attention", StringComparison.Ordinal) && l.Select(b) is not null).Select(l => l.Select(b)!)];

    /// <summary>f32 Q / K / V of <paramref name="batch"/> sequences (the batched form above one), lowered at fast matrix precision (f16 products).</summary>
    private static (KernelProgram Program, string QueryRows) Lower(int batch, int rows, int keys, int heads)
    {
        const int d = 64;
        var tg = new TG();
        var q = tg.InF("q", TG.T, heads, d);
        var k = tg.InF("k", Dim.Of((long)batch * keys), heads, d);
        var v = tg.InF("v", Dim.Of((long)batch * keys), heads, d);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(d)) };
        if (batch > 1 || keys != rows)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)rows));
            attributes.Add((BatchedAttention.KeysAttribute, (long)keys));
        }

        var o = tg.B.Emit1("Attention", [q, k, v], Attributes.From([.. attributes]));
        tg.B.Output("o", o);
        var graph = tg.B.Build();
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [q, k, v], Outputs = [o], DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 170,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = batch * rows, MatrixPrecision = MatrixPrecision.Fast },
        });
        return (program, "T");
    }
}
