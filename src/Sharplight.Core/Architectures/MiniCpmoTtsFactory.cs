using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Creates the <see cref="MiniCpmoTts"/> token generator of MiniCPM-o's TTS models (built by <see cref="MiniCpmoTtsAdapter"/>). It needs the LLM's hidden states,
/// so it is no <see cref="Speech.ISpeechSynthesizer"/> of its own: <c>Create&lt;ISpeechSynthesizer&gt;</c> finds no client for such a model.
/// </summary>
internal sealed class MiniCpmoTtsFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(MiniCpmoTts);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => MiniCpmoTts.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new MiniCpmoTts(model);
}
