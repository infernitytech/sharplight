using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the audio tower graph (<see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>) of Qwen2.5-Omni's audio input (<see cref="AudioTowerParameters.ChunkedWhisper"/>,
/// transformers' <c>Qwen2_5OmniAudioEncoder</c>): the recording's log-mel frames are cut into chunks of <see cref="AudioTowerParameters.ChunkFrames"/> frames
/// (<c>n_window</c> · 2), each encoded on its own. The host lays the chunks of one pass back to back in slots of <see cref="SlotFrames"/> frames
/// [F, mel bins] (F a symbol, a multiple of <see cref="SlotFrames"/>; zeros after each chunk's frames); Whisper's two <c>Conv1d</c> layers (strides 1 and 2,
/// GELU) run over the whole map, the first one's rows multiplied by <see cref="PooledWhisperAudioTowerGraph.ConvMaskInput"/> (zero past each chunk's
/// frames, so that every chunk sees zero padding as when it is convolved alone); the sinusoid positions restart in every chunk
/// (<see cref="ChunkedAudioTowerGraph.PositionsInput"/>); pre-norm transformer layers attend within each chunk's real rows
/// (<see cref="ChunkedAudioTowerGraph.SpansInput"/>); then the mean of every two rows (<c>avg_pooler</c>), the output LayerNorm (<c>ln_post</c>) and
/// <c>projector</c> (<c>proj</c>): [F / 4, out] rows (<see cref="WellKnown.EncoderSymbol"/>), of which the host keeps each chunk's real ones.
/// Host side: <see cref="Speech.ChunkedWhisperAudioLayout"/>, <see cref="Speech.ChunkedWhisperAudioEncoder"/>.
/// </summary>
internal static class ChunkedWhisperAudioTowerGraph
{
    /// <summary>
    /// Frames per chunk slot: the chunk's frames, then zeros that separate it from the next chunk, so that slots start at even rows after the stride-2
    /// convolution and at whole pooled rows after the pool (a multiple of four).
    /// </summary>
    /// <param name="p">The tower parameters.</param>
    public static int SlotFrames(AudioTowerParameters p) => ((p.ChunkFrames + 1 + 3) / 4) * 4;

    /// <summary>The f32 kernel views of the convolutions (same as the Whisper tower's).</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weight">Looks up a weight.</param>
    public static IEnumerable<WeightInfo> DerivedWeights(AudioTowerParameters p, Func<string, WeightInfo?> weight) => WhisperAudioTowerGraph.DerivedWeights(p, weight);

    /// <summary>Builds the graph.</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical and derived weights.</param>
    /// <exception cref="NotSupportedException">The tower does not have two convolutions or pools other than pairs of rows.</exception>
    public static ComputeGraph Build(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        if (p.ConvCount != 2 || p.PoolStep != 2)
        {
            throw new NotSupportedException($"The chunked Whisper audio tower needs two convolutions and a pool of two rows, the checkpoint has {p.ConvCount} and {p.PoolStep}.");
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
                    x = b.Mul(x, b.Input(PooledWhisperAudioTowerGraph.ConvMaskInput, InputRole.Other, DataType.F32, new Shape(x.Shape[0], 1)), "audio.conv0_masked");
                }
            }

            var positions = b.Input(ChunkedAudioTowerGraph.PositionsInput, InputRole.Positions, DataType.I32, new Shape(x.Shape[0]));
            x = b.Add(x, b.Gather(b.Weight($"{P}position_embedding.weight"), positions), "audio.positioned");
            spans = b.Input(ChunkedAudioTowerGraph.SpansInput, InputRole.RowSpans, DataType.I32, new Shape(x.Shape[0], 2));
        }

        x = AudioTowerLayers.Build(b, x, p, spans);
        long width = x.Shape[1].Fixed;
        x = b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, p.PoolStep, width }), ("outer_symbol", WellKnown.EncoderSymbol)));
        x = b.Emit1("Reduce", [x], Attributes.From(("mode", "mean"), ("axes", new long[] { 1 }), ("keepdims", false)), "audio.pooled");
        x = TowerBlocks.LayerNorm(b, x, P + "output_norm", p.Eps);
        x = AudioTowerLayers.Linear(b, x, P + "projector", ChunkedAudioTowerGraph.EmbeddingsOutput);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, x);
        return b.Build();
    }
}
