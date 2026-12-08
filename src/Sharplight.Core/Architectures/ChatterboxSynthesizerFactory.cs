using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechSynthesizer"/> of Chatterbox models (built by <see cref="ChatterboxAdapter"/>).</summary>
internal sealed class ChatterboxSynthesizerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechSynthesizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => ChatterboxSynthesizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new ChatterboxSynthesizer(model);

    /// <inheritdoc/>
    /// <remarks>
    /// What the synthesizer keeps after a request (#2469): the T3 text-to-speech-token model's two sessions (conditional and unconditional
    /// guidance) over its multimodal decode graph, the conditioning graph, the S3Gen flow encoder and estimator and the HiFT vocoder at their
    /// built sizes, and, once a request cloned a voice, the voice encoder, speech tokenizer and speaker encoder (<see cref="ChatterboxVoiceCloning"/>).
    /// </remarks>
    public ModelFootprint? EstimateFootprint(TaskModel model)
    {
        var footprint = new GraphFootprint(model)
            .HoldSession(WellKnown.DecodeMultimodalGraph)
            .HoldSession(WellKnown.DecodeMultimodalGraph);
        string[] roles = ChatterboxVoiceCloning.Supports(model)
            ? [ChatterboxAdapter.ConditionRole, ChatterboxAdapter.FlowEncoderRole, ChatterboxAdapter.EstimatorRole, ChatterboxAdapter.VocoderRole,
                ChatterboxAdapter.VoiceEncoderRole, ChatterboxAdapter.SpeechTokenizerRole, ChatterboxAdapter.SpeakerEncoderRole]
            : [ChatterboxAdapter.ConditionRole, ChatterboxAdapter.FlowEncoderRole, ChatterboxAdapter.EstimatorRole, ChatterboxAdapter.VocoderRole];
        foreach (string role in roles)
        {
            // CompileComponent without a graph name compiles the component's first graph.
            footprint.Hold(role, model.Description.Component(role).Graphs[0]);
        }

        return footprint.Total;
    }
}
