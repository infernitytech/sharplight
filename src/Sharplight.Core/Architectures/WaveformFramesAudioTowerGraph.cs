using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the audio tower graph (<see cref="ChunkedAudioTowerGraph.AudioEncodeGraph"/>) of the encoder-free <see cref="AudioTowerParameters.WaveformFrames"/>
/// tower (Gemma 4 unified, llama.cpp's <c>mtmd_graph_gemma4ua</c>): the waveform frames [F, samples per frame] (F a symbol: one row per 40-ms frame
/// at 16 kHz) through a weightless RMS norm and <c>audio.projector.weight</c> [out, samples per frame]: [F, out] rows. Rows are independent, so the host
/// may encode a long recording in several passes. Host side: <see cref="Speech.WaveformFramesAudioEncoder"/>.
/// </summary>
internal static class WaveformFramesAudioTowerGraph
{
    /// <summary>Builds the graph.</summary>
    /// <param name="p">The tower parameters.</param>
    /// <param name="weights">Looks up the canonical weights.</param>
    public static ComputeGraph Build(AudioTowerParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(ChunkedAudioTowerGraph.AudioEncodeGraph, weights);
        var x = b.Input(ChunkedAudioTowerGraph.FeaturesInput, InputRole.AudioFeatures, DataType.F32, new Shape(Dim.Sym(WellKnown.AudioFrameSymbol), p.Hidden));
        x = b.RmsNorm(x, null, p.Eps);
        x = b.Linear(x, AudioTowerParameters.WeightPrefix + "projector.weight", null, ChunkedAudioTowerGraph.EmbeddingsOutput);
        b.Output(ChunkedAudioTowerGraph.EmbeddingsOutput, x);
        return b.Build();
    }
}
