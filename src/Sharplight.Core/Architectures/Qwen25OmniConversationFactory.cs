using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Creates the <see cref="ISpeechConversation"/> of a Qwen2.5-Omni thinker whose release folder has the talker and token2wav (#1029): the chat model (kind
/// <see cref="ModelKinds.TextGeneration"/>) as a spoken conversation, <see cref="Qwen25OmniConversation"/>. The talker and token2wav are found by the importer
/// (<see cref="ModelImporterCatalog.FindPairedModels"/>) and loaded with the thinker's first device on the first turn.
/// </summary>
/// <param name="services">The container, for the <see cref="ModelLoader"/> that loads the talker and token2wav.</param>
internal sealed class Qwen25OmniConversationFactory(IServiceProvider services) : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.TextGeneration;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechConversation);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => Qwen25OmniChatSpeech.Speaks(model.Definition) && Paired(model) is not null;

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model)
    {
        var (talker, decoder) = Paired(model) ?? throw new NotSupportedException("The Qwen2.5-Omni thinker's folder has no talker and token2wav beside it.");
        var loader = services.GetRequiredService<ModelLoader>();
        var options = new TaskLoadOptions
        {
            Devices = model.Options.Devices.Count > 0 ? [model.Options.Devices[0]] : [],
            Artifacts = model.Options.Artifacts,
            Log = model.Options.Log,
        };
        var speech = new Qwen25OmniChatSpeech(model.Definition, token =>
        {
            var first = TaskModel.Load(loader, talker, options, token);
            try
            {
                return (first, TaskModel.Load(loader, decoder, options, token));
            }
            catch
            {
                first.Dispose();
                throw;
            }
        }, model.CancellationToken);
        return new Qwen25OmniConversation(model, speech);
    }

    private (string Talker, string Decoder)? Paired(TaskModel model)
    {
        if (model.Source.Path is not { Length: > 0 } path)
        {
            return null;
        }

        var paired = services.GetRequiredService<ModelLoader>().Importers.FindPairedModels(path);
        return paired.TryGetValue(AuxiliaryRoles.SpeechGenerator, out var talker) && paired.TryGetValue(AuxiliaryRoles.SpeechDecoder, out var decoder) ? (talker, decoder) : null;
    }
}
