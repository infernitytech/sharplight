using Sharplight.Graph;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The o projection's split rows written by <c>fe</c>'s epilogue (#1712, <c>SHARPLIGHT_ATTN_SPLIT_OUT</c>): bidirectional attention whose
/// output only the o projection (a split-f16 GEMM) reads writes the GEMM's block-scaled rows (<c>O_SPLIT</c>; under strict precision
/// block-split rows) instead of f32 rows that a <c>split_rows</c> launch converts. A ViT-like layer: x [197 B, 768] → [768 → 2304] + bias →
/// q, k, v slices → 12 heads of 64 → attention → [768 → 768] + bias.
/// </summary>
public sealed class EncoderAttentionSplitOutputTests
{
    private const int Tokens = 197;
    private const int Heads = 12;
    private const int HeadSize = 64;
    private const int Hidden = Heads * HeadSize;

    /// <summary>
    /// Fast matrix precision plans the rows (and the o projection reads them with per-block scales); an attention output that is also an
    /// output of the segment (not in the arena) and a device without the MMA fragment layout (no register softmax) keep the f32 output.
    /// </summary>
    [Theory]
    [InlineData(false, true, true)]
    [InlineData(true, true, false)]
    [InlineData(false, false, false)]
    public void AttentionWritesTheProjectionsRows(bool outputElsewhere, bool mmaLayout, bool expected)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionSplitOutput, "SHARPLIGHT_ATTN_SPLIT_OUT=0");
        var (graph, x, outputs) = Layer(8, Tokens, outputElsewhere);
        var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = outputs, DeviceSlot = 0 };
        var features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps };
        if (mmaLayout)
        {
            features.Add(DeviceFeatures.MatrixMmaLayout);
        }

        var program = GraphLowerer.Lower(segment, new SlangCompiler(), new LoweringOptions
        {
            Features = features,
            MaxSharedMemory = 49152,
            ComputeUnits = 128,
            SubgroupSize = 32,
            Compile = new CompileOptions { MaxTokens = 8, MatrixPrecision = MatrixPrecision.Fast },
        });

        string launches = string.Join("; ", program.Launches.Select(l => l.Name));
        Assert.True(launches.Contains("→block-split", StringComparison.Ordinal) == expected, launches);
        if (expected)
        {
            // The o projection takes the rows with per-block scales (its own conversion is left for steps fe does not write).
            Assert.Contains("[768→768] f32 x→block-scaled f16", launches, StringComparison.Ordinal);
            Assert.DoesNotContain("[768→768] f32 x→scaled f16", launches, StringComparison.Ordinal);
        }
    }

    /// <summary>
    /// The layer on the device under test at fast matrix precision against the CPU's f32 oracle: images at batch 1 and 8, one sequence of
    /// 5 rows (fe, but the o projection's matvecs: no rows written) and of 40 rows, and with the attention's output also an output of the
    /// segment (no rows). The launches show whether the rows were written.
    /// </summary>
    [Theory]
    [InlineData(1, Tokens, false)]
    [InlineData(8, Tokens, false)]
    [InlineData(8, Tokens, true)]
    [InlineData(5, 1, false)]
    [InlineData(40, 1, false)]
    public void LayerMatchesCpu(int batch, int tokens, bool outputElsewhere)
    {
        var (graph, x, _) = Layer(batch, tokens, outputElsewhere);
        var step = new Step(batch, 0, (x, Rnd.F((long)batch * tokens * Hidden, 1712, 1f)));
        ICompiledSegment? segment = null;
        Diff.Check("Attention.split-output", graph, [step], atol: 2e-2, rtol: 2e-2, maxTokens: batch, precision: MatrixPrecision.Fast,
            what: $"b={batch} tokens={tokens} outputElsewhere={outputElsewhere}", inspect: m =>
            {
                segment = m.Segments[0];
                ConvChannelsLastTests.SetProfile(segment);
            });
        var features = Gpu.Device!.Info.Features;
        if (Sharplight.Shaders.DiagnosticSwitches.AttentionSplitOutput && features.Contains(DeviceFeatures.MatrixF16) && features.Contains(DeviceFeatures.MatrixMmaLayout)
            && segment is not null && ConvChannelsLastTests.LaunchNames(segment) is { } names)
        {
            Assert.True(names.Any(n => n.Contains("→block-split", StringComparison.Ordinal)) == (!outputElsewhere && batch * tokens > 8), string.Join("; ", names));
        }
    }

    /// <summary>
    /// The layer for up to <paramref name="batch"/> sequences of <paramref name="tokens"/> rows (rows <paramref name="tokens"/> T; one
    /// sequence of T rows for 1); <paramref name="outputElsewhere"/> also outputs the attention's output.
    /// </summary>
    private static (ComputeGraph Graph, Value X, Value[] Outputs) Layer(int batch, int tokens, bool outputElsewhere)
    {
        var tg = new TG();
        var x = tg.InF("x", tokens == 1 ? TG.T : TG.T * tokens, Hidden);
        var w = tg.Const("w", Rnd.F(3L * Hidden * Hidden, 2, 0.05f), 3 * Hidden, Hidden);
        var bias = tg.Const("b", Rnd.F(3 * Hidden, 3, 0.1f), 3 * Hidden);
        var y = tg.B.Add(tg.B.MatMul(x, w), bias);
        Value Part(int i) => tg.B.Reshape(tg.B.Slice(y, -1, i * Hidden, Hidden), 0, Heads, HeadSize);
        var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(HeadSize)) };
        if (batch > 1 && tokens > 1)
        {
            attributes.Add((BatchedAttention.RowsAttribute, (long)tokens));
            attributes.Add((BatchedAttention.KeysAttribute, (long)tokens));
        }

        var a = tg.B.Emit1("Attention", [Part(0), Part(1), Part(2)], Attributes.From([.. attributes]));
        var wo = tg.Const("wo", Rnd.F((long)Hidden * Hidden, 4, 0.05f), Hidden, Hidden);
        var bo = tg.Const("bo", Rnd.F(Hidden, 5, 0.1f), Hidden);
        var o = tg.B.Add(tg.B.MatMul(tg.B.Reshape(a, 0, Hidden), wo), bo);
        tg.B.Output("o", o);
        Value[] outputs = [o];
        if (outputElsewhere)
        {
            tg.B.Output("a", a);
            outputs = [o, a];
        }

        return (tg.B.Build(), x, outputs);
    }
}
