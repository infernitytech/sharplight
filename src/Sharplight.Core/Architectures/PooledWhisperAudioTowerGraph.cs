using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the audio tower graph (<see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>) of MiniCPM-o's audio input (<see cref="AudioTowerParameters.PooledWhisper"/>,
/// openbmb's <c>get_audio_embedding</c>): the log-mel frames of one window [F, mel bins] (F a symbol, a multiple of 2 · <see cref="AudioTowerParameters.PoolStep"/>;
/// the host pads the real frames with zeros) through Whisper's two <c>Conv1d</c> layers (strides 1 and 2, GELU) — the first one's rows multiplied by
/// <see cref="ConvMaskInput"/> so that rows past the real frames can act as the zero padding of the second convolution — then the learned positions of the
/// rows (<see cref="ChunkedAudioTowerGraph.PositionsInput"/>), pre-norm transformer layers whose attention stays within the row spans of
/// <see cref="ChunkedAudioTowerGraph.SpansInput"/> (block-causal chunks, cut at the real rows), the output LayerNorm, <c>projector.1</c>, the activation,
/// the mean of every <see cref="AudioTowerParameters.PoolStep"/> consecutive rows and <c>projector.2</c>: [F / (2 · pool), out] rows
/// (<see cref="WellKnown.EncoderSymbol"/>). Pooling before <c>projector.2</c> equals the reference's pooling after it (a linear layer commutes with a mean).
/// Host-side inputs: <see cref="Speech.PooledWhisperAudioLayout"/>.
/// </summary>
internal static class PooledWhisperAudioTowerGraph
{
    /// <summary>The f32 [F, 1] mask over the first convolution's rows (1: keep, 0: zero).</summary>
    public const string ConvMaskInput = "conv_mask";

    /// <summary>The f32 kernel views of the convolutions (same as the Whisper tower's).</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weight">Looks up a weight.</param>
    public static IEnumerable<WeightInfo> DerivedWeights(AudioTowerParameters p, Func<string, WeightInfo?> weight) => WhisperAudioTowerGraph.DerivedWeights(p, weight);

    /// <summary>Builds the graph.</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical and derived weights.</param>
    /// <exception cref="NotSupportedException">The tower does not have two convolutions.</exception>
    public static ComputeGraph Build(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        if (p.ConvCount != 2)
        {
            throw new NotSupportedException($"The pooled Whisper audio tower needs two convolutions, the checkpoint has {p.ConvCount}.");
        }

        const string P = AudioTowerParameters.WeightPrefix;
        var b = new GraphBuilder(ChunkedAudioTowerGraph.AudioEncodeGraph, weights);
        Value x;
        Value spans;
        using (b.Group("audio.stem"))
        {
            x = b.Input(ChunkedAudioTowerGraph.FeaturesInput, InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.AudioFrameSymbol), p.MelBins));
            for (int i = 0; i < p.ConvCount; i++)
            {
                string bias = $"{P}conv.{i}.bias";
                Value[] inputs = b.HasWeight(bias) ? [x, b.Weight(WhisperAudioTowerGraph.KernelName(i)), b.Weight(bias)] : [x, b.Weight(WhisperAudioTowerGraph.KernelName(i))];
                var attributes = Attributes.From(("stride", i == 0 ? 1L : 2L), ("pad_left", 1L), ("pad_right", 1L));
                x = TowerBlocks.Activation(b, b.Emit1("Conv1d", inputs, attributes, $"audio.conv{i}"), "gelu");
                if (i == 0)
                {
                    x = b.Mul(x, b.Input(ConvMaskInput, InputRole.Other, DataType.F32, new Shape(x.Shape[0], 1)), "audio.conv0_masked");
                }
            }

            var positions = b.Input(ChunkedAudioTowerGraph.PositionsInput, InputRole.Positions, DataType.I32, new Shape(x.Shape[0]));
            x = b.Add(x, b.Gather(b.Weight($"{P}position_embedding.weight"), positions), "audio.positioned");
            spans = b.Input(ChunkedAudioTowerGraph.SpansInput, InputRole.RowSpans, DataType.I32, new Shape(x.Shape[0], 2));
        }

        // Whisper's encoder MLP is GELU; the activation key is the projector's (ReLU).
        x = AudioTowerLayers.Build(b, x, p with { Activation = "gelu" }, spans);
        x = TowerBlocks.LayerNorm(b, x, P + "output_norm", p.Eps);
        x = AudioTowerLayers.Linear(b, x, P + "projector.1", "audio.projector1");
        x = TowerBlocks.Activation(b, x, p.Activation);
        if (p.PoolStep > 1)
        {
            long width = x.Shape[1].Fixed;
            x = b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, p.PoolStep, width }), ("outer_symbol", WellKnown.EncoderSymbol)));
            x = b.Emit1("Reduce", [x], Attributes.From(("mode", "mean"), ("axes", new long[] { 1 }), ("keepdims", false)), "audio.pooled");
        }

        x = AudioTowerLayers.Linear(b, x, P + "projector.2", ChunkedAudioTowerGraph.EmbeddingsOutput);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, x);
        return b.Build();
    }
}
