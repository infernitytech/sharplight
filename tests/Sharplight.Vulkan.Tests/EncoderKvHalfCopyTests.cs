using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The f16 K / V rows of an encoder's fused Q / K / V projection (#1705, <c>SHARPLIGHT_ATTN_KV_F16_COPY</c>): under single f16 products
/// (fast matrix precision) the split-f16 GEMM's store and its split-K reduction write the K / V columns as f16 rows (<c>Y_HALF</c>), which
/// bidirectional attention reads as an f16 cache, and skip their f32 rows. The copy rounds as <c>fe</c>'s own conversion of f32 tiles, so
/// the attention's products are unchanged. A ViT-like layer: x [197 B, 768] → [768 → 2304] + bias → q, k, v slices → 12 heads of 64.
/// </summary>
public sealed class EncoderKvHalfCopyTests
{
    private const int Tokens = 197;
    private const int Heads = 12;
    private const int HeadSize = 64;
    private const int Hidden = Heads * HeadSize;

    /// <summary>Fast matrix precision plans the copy; strict precision (f32 attention products) and a K slice read elsewhere do not.</summary>
    [Theory]
    [InlineData(MatrixPrecision.Fast, false, true)]
    [InlineData(MatrixPrecision.Strict, false, false)]
    [InlineData(MatrixPrecision.Fast, true, false)]
    public void ProjectionWritesHalfKeysAndValues(MatrixPrecision precision, bool keysElsewhere, bool expected)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionKvHalfCopy, "SHARPLIGHT_ATTN_KV_F16_COPY=0");
        var (graph, x, outputs) = Layer(8, Tokens, keysElsewhere);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = outputs, DeviceSlot = 0 };
        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.MatrixMmaLayout, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = 8, MatrixPrecision = precision },
        });

        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        Assert.True(launches.Contains("→f16 k/v", StringComparison.Ordinal) == expected, launches);
    }

    /// <summary>
    /// The layer on the device under test at fast matrix precision against the CPU's f32 oracle: images at batch 1 (split-K GEMM and
    /// reduction on most GPUs) and 8 (the GEMM's own store), one sequence of 5 rows (the matvecs, whose rows a conversion launch copies)
    /// and of 40 rows, and with a K slice that is also an output (no copy). The launches show whether the copy was written.
    /// </summary>
    [Theory]
    [InlineData(1, Tokens, false)]
    [InlineData(8, Tokens, false)]
    [InlineData(8, Tokens, true)]
    [InlineData(5, 1, false)]
    [InlineData(40, 1, false)]
    public void LayerMatchesCpu(int batch, int tokens, bool keysElsewhere)
    {
        var (graph, x, _) = Layer(batch, tokens, keysElsewhere);
        var step = new Step(batch, 0, (x, Rnd.F((long)batch * tokens * Hidden, 1705, 1f)));
        ICompiledSegment? segment = null;
        Diff.Check("Attention.kv-half-copy", graph, [step], atol: 2e-2, rtol: 2e-2, maxTokens: batch, precision: MatrixPrecision.Fast,
            what: $"b={batch} tokens={tokens} keysElsewhere={keysElsewhere}", inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        var features = Gpu.Device!.Info.Features;
        if (Sharplight.Shaders.DiagnosticSwitches.AttentionKvHalfCopy && features.Contains(DeviceFeatures.MatrixF16) && features.Contains(DeviceFeatures.MatrixMmaLayout)
            && segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.True(names.Any(n => n.Contains("k/v", StringComparison.Ordinal)) == !keysElsewhere, string.Join("; ", names));
        }
    }

    /// <summary>
    /// The layer for up to <paramref name="batch"/> sequences of <paramref name="tokens"/> rows (rows <paramref name="tokens"/> T; one
    /// sequence of T rows for 1); <paramref name="keysElsewhere"/> also outputs the K slice.
    /// </summary>
    private static (ComputeGraph Graph, Value X, Value[] Outputs) Layer(int batch, int tokens, bool keysElsewhere)
    {
        var tg = new TG();
        var x = tg.InF("x", tokens == 1 ? TG.T : TG.T * tokens, Hidden);
        var w = tg.Const("w", Rnd.F(3L * Hidden * Hidden, 2, 0.05f), 3 * Hidden, Hidden);
        var bias = tg.Const("b", Rnd.F(3 * Hidden, 3, 0.1f), 3 * Hidden);
        var y = tg.B.Add(tg.B.MatMul(x, w), bias);
        Value Part(int i) => tg.B.Reshape(tg.B.Slice(y, -1, i * Hidden, Hidden), 0, Heads, HeadSize);
        var k = Part(1);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(HeadSize)) };
        if (batch > 1 && tokens > 1)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)tokens));
            attributes.Add((BatchedAttention.KeysAttribute, (long)tokens));
        }

        var o = tg.B.Emit1("Attention", [Part(0), k, Part(2)], Attributes.From([.. attributes]));
        tg.B.Output("o", o);
        Value[] outputs = [o];
        if (keysElsewhere)
        {
            var kOut = tg.B.Emit1("Mul", [k, tg.Const("two", [2f], 1)], null);
            tg.B.Output("k", kOut);
            outputs = [o, kOut];
        }

        return (tg.B.Build(), x, outputs);
    }
}
