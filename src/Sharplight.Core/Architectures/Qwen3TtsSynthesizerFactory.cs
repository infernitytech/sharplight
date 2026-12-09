using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechSynthesizer"/> of Qwen3-TTS models (built by <see cref="Qwen3TtsAdapter"/>).</summary>
internal sealed class Qwen3TtsSynthesizerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechSynthesizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => Qwen3TtsSynthesizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new Qwen3TtsSynthesizer(model);

    /// <inheritdoc/>
    /// <remarks>
    /// What the synthesizer keeps after a request (#2469): the talker's session over its multimodal decode graph and the code predictor's
    /// session, each with its own KV cache at the view's context, the codec decoder at its built sizes, and, in the Base models once a request
    /// cloned a voice, the speaker encoder and the codec encoder.
    /// </remarks>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var footprint = new GraphFootprint(model)
            .HoldSession(WellKnown.DecodeMultimodalGraph)
            .HoldSession(Qwen3TtsAdapter.CodePredictorGraph)
            .Hold(Qwen3TtsAdapter.CodecRole, AudioCodecGraphs.DecodeGraph);
        if (model.Description.TryGetComponent(Qwen3TtsAdapter.SpeakerEncoderRole, out _) && model.Description.TryGetComponent(Qwen3TtsAdapter.CodecEncoderRole, out _))
        {
            footprint.Hold(Qwen3TtsAdapter.SpeakerEncoderRole, EcapaTdnnGraph.GraphName).Hold(Qwen3TtsAdapter.CodecEncoderRole, AudioCodecGraphs.EncodeGraph);
        }

        return footprint.Total;
    }
}
