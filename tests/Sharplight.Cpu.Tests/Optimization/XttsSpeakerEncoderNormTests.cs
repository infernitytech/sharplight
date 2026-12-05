using Sharplight.Architectures;
using Sharplight.Graph;
using static Sharplight.Cpu.Tests.Optimization.FusionKit;

namespace Sharplight.Cpu.Tests.Optimization;

/// <summary>
/// XTTS v2's speaker encoder batch norms as per-channel scales and shifts derived from the running statistics (#1568): every norm is applied,
/// those directly after a convolution fold into it, and the optimized graph computes the same embedding.
/// </summary>
public class XttsSpeakerEncoderNormTests
{
    private const string P = "hifigan_decoder.speaker_encoder.";
    private const int MelBins = 64;
    private const int Frames = 12;

    // A tiny ResNet speaker encoder in Coqui's layout: stem 2 channels, stages of 2 / 3 / 3 / 4 channels, squeeze-and-excitation width 2.
    private static (TestGraph Graph, List<string> Norms) Weights()
    {
        var tg = new TestGraph();
        var norms = new List<string>();
        int seed = 1;
        float[] R(int n, float scale = 0.3f) => Kit.Rand(n, seed++, scale);
        void Norm(string n, int c)
        {
            tg.WF(n + "weight", R(c).Select(v => v + 1).ToArray(), c);
            tg.WF(n + "bias", R(c), c);
            tg.WF(n + "running_mean", R(c), c);
            tg.WF(n + "running_var", R(c).Select(v => (v * v) + 0.5f).ToArray(), c);
            norms.Add(n);
        }

        void Conv(string n, int o, int i, int k)
        {
            tg.WF(n + ".weight", R(o * i * k * k), o, i, k, k);
        }

        Conv(P + "conv1", 2, 1, 3);
        tg.WF(P + "conv1.bias", R(2), 2);
        Norm(P + "bn1.", 2);
        int[] blocks = [3, 4, 6, 3];
        int[] widths = [2, 3, 3, 4];
        int inputs = 2;
        for (int s = 0; s < blocks.Length; s++)
        {
            for (int i = 0; i < blocks[s]; i++)
            {
                string n = $"{P}layer{s + 1}.{i}.";
                int c = widths[s];
                Conv(n + "conv1", c, inputs, 3);
                Norm(n + "bn1.", c);
                Conv(n + "conv2", c, c, 3);
                Norm(n + "bn2.", c);
                tg.WF(n + "se.fc.0.weight", R(2 * c), 2, c);
                tg.WF(n + "se.fc.0.bias", R(2), 2);
                tg.WF(n + "se.fc.2.weight", R(c * 2), c, 2);
                tg.WF(n + "se.fc.2.bias", R(c), c);
                if (i == 0 && (s > 0 || inputs != c))
                {
                    Conv(n + "downsample.0", c, inputs, 1);
                    Norm(n + "downsample.1.", c);
                }

                inputs = c;
            }
        }

        int channels = inputs * (MelBins / 8);
        tg.WF(P + "attention.0.weight", R(5 * channels), 5, channels, 1);
        tg.WF(P + "attention.0.bias", R(5), 5);
        Norm(P + "attention.2.", 5);
        tg.WF(P + "attention.3.weight", R(channels * 5), channels, 5, 1);
        tg.WF(P + "attention.3.bias", R(channels), channels);
        tg.WF(P + "fc.weight", R(6 * 2 * channels), 6, 2 * channels);
        tg.WF(P + "fc.bias", R(6), 6);
        return (tg, norms);
    }

    [Fact]
    public void Norms_after_convolutions_fold_and_the_embedding_is_unchanged()
    {
        var (tg, norms) = Weights();
        var g = XttsSpeakerEncoderGraph.Build(n => tg.Weights.GetValueOrDefault(n), MelBins);

        // Every norm is applied, as the derived scale and shift.
        var weights = g.Weights.Select(v => v.Name).ToHashSet();
        foreach (string n in norms)
        {
            string suffix = n.EndsWith("attention.2.", StringComparison.Ordinal) ? "norm" : "norm2d";
            Assert.Contains(n + suffix + ".scale", weights);
            Assert.Contains(n + suffix + ".shift", weights);
            Assert.DoesNotContain(n + "running_var", weights);
        }

        // Before optimization each block's bn2 and the three downsample.1 (stages 2-4) scale a convolution's output; after it no per-channel Mul / Add of a weight or
        // constant reads one (the squeeze-and-excitation gate and the residual still do).
        Assert.Equal(16 + 3, ScaledConvOutputs(g));
        var optimized = Optimize(g);
        Assert.Equal(0, ScaledConvOutputs(optimized));

        var mel = g.Inputs[0];
        var data = Kit.Rand(Frames * MelBins, 7, 2f);
        var p = Kit.P(Frames);
        using var a = Kit.Compile(g);
        using var b = Kit.Compile(optimized);
        Kit.Set(a, mel, data);
        Kit.Set(b, optimized.Inputs[0], data);
        a.Run(p);
        b.Run(p);
        Kit.AssertClose(Kit.Out(a, XttsSpeakerEncoderGraph.EmbeddingOutput, p), Kit.Out(b, XttsSpeakerEncoderGraph.EmbeddingOutput, p), atol: 1e-5, rtol: 1e-4);
    }

    private static int ScaledConvOutputs(ComputeGraph g)
    {
        var convs = g.Nodes.Where(n => n.Op.Name is "SequenceConv2d" or "Conv1d").SelectMany(n => n.Outputs).ToHashSet();
        return g.Nodes.Count(n => n.Op.Name == "Mul" && n.Inputs.Any(convs.Contains) && n.Inputs.Any(v => v.Kind is ValueKind.Weight or ValueKind.Constant));
    }
}
