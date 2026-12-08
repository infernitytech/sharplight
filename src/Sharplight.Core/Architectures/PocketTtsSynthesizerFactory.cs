using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechSynthesizer"/> of Pocket TTS models (built by <see cref="PocketTtsAdapter"/>).</summary>
internal sealed class PocketTtsSynthesizerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechSynthesizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => PocketTtsSynthesizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new PocketTtsSynthesizer(model);

    /// <inheritdoc/>
    /// <remarks>
    /// The synthesizer keeps every graph a request compiled at its built sizes (#2469): the text model's step, the flow network and the codec
    /// decoder, and the voice encoder once a request cloned a voice (when the model has one).
    /// </remarks>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var footprint = new GraphFootprint(model)
            .Hold(PocketTtsAdapter.TextModelRole, PocketTtsGraph.StepGraph)
            .Hold(PocketTtsAdapter.FlowRole, PocketTtsGraph.FlowGraph)
            .Hold(PocketTtsAdapter.CodecRole, AudioCodecGraphs.DecodeGraph);
        if (model.Description.TryGetComponent(PocketTtsAdapter.VoiceEncoderRole, out _))
        {
            footprint.Hold(PocketTtsAdapter.VoiceEncoderRole, AudioCodecGraphs.EncodeGraph);
        }

        return footprint.Total;
    }
}
