using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Creates the <see cref="MiniCpmoChatTts"/> decoder of MiniCPM-o 2.6's TTS models (built by <see cref="MiniCpmoChatTtsAdapter"/>). It needs the LLM's hidden state
/// at <c>&lt;|spk|&gt;</c>, so it is no <see cref="Speech.ISpeechSynthesizer"/> of its own.
/// </summary>
internal sealed class MiniCpmoChatTtsFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechSynthesis;

    /// <inheritdoc/>
    public Type ClientType => typeof(MiniCpmoChatTts);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => MiniCpmoChatTts.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new MiniCpmoChatTts(model);
}
