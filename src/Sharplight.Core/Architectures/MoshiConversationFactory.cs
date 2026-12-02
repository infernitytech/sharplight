using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechConversation"/> of Moshi models (built by <see cref="MoshiAdapter"/>).</summary>
internal sealed class MoshiConversationFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechToSpeech;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechConversation);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => MoshiConversation.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new MoshiConversation(model);
}
