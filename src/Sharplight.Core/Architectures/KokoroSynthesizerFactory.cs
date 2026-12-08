using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechSynthesizer"/> of Kokoro models (built by <see cref="KokoroAdapter"/>).</summary>
internal sealed class KokoroSynthesizerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechSynthesizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => KokoroSynthesizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new KokoroSynthesizer(model);

    /// <inheritdoc/>
    /// <remarks>
    /// The synthesizer keeps both graphs once a request compiled them (#2469): the text encoder at its phoneme context, the acoustic decoder at its
    /// frame bound, as <see cref="KokoroSynthesizer"/> passes them to <see cref="TaskModel.Compile"/>.
    /// </remarks>
    public ModelFootprint? EstimateFootprint(TaskModel model) => new GraphFootprint(model)
        .HoldGraph(model.ComponentGraph(KokoroAdapter.TextRole), null, KokoroSynthesizer.ContextLength(model))
        .HoldGraph(model.ComponentGraph(KokoroAdapter.AcousticRole), null, KokoroSynthesizer.MaxFrames(model))
        .Total;
}
