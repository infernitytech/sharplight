using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>Creates <see cref="ISpokenLanguageIdentifier"/>s for <see cref="ModelKinds.SpokenLanguageIdentification"/> models with the <see cref="SpokenLanguageGraphs.Graph"/> graph.</summary>
internal sealed class SpokenLanguageIdentifierFactory : ITaskClientFactory
{
    public string Kind => ModelKinds.SpokenLanguageIdentification;

    public Type ClientType => typeof(ISpokenLanguageIdentifier);

    public bool CanCreate(TaskModel model)
        => model.Description.Components.Any(c => c.Role == ModelComponentRoles.Encoder && c.Graphs.Contains(SpokenLanguageGraphs.Graph));

    public ITaskClient Create(TaskModel model) => new SpokenLanguageIdentifierClient(model);
}
