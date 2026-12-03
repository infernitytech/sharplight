using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Creates the <see cref="Qwen25OmniTalker"/> of Qwen2.5-Omni's talker (built by <see cref="Qwen25OmniTalkerAdapter"/>). It needs the thinker's hidden states,
/// so it is no <see cref="Speech.ISpeechSynthesizer"/> of its own: <c>Create&lt;ISpeechSynthesizer&gt;</c> finds no client for such a model.
/// </summary>
internal sealed class Qwen25OmniTalkerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(Qwen25OmniTalker);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => Qwen25OmniTalker.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new Qwen25OmniTalker(model);
}
