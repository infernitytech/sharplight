using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// Creates the <see cref="IBioSequenceModel"/> of a model: <see cref="BioSequenceModelClient"/> for models with a <see cref="WellKnown.PredictMaskedGraph"/>
/// (masked language models), <see cref="CausalBioSequenceModelClient"/> for language models marked with a <see cref="CanonicalKeys.BioSequenceAlphabet"/>
/// (Evo). Registered for <see cref="ModelKinds.BioSequence"/> and for language models (<see cref="ModelKinds.TextGeneration"/>), the kind encoders and
/// causal DNA models import as.
/// </summary>
/// <param name="kind">The model kind served.</param>
internal sealed class BioSequenceModelFactory(string kind) : ITaskClientFactory
{
    public string Kind => kind;

    public Type ClientType => typeof(IBioSequenceModel);

    public bool CanCreate(TaskModel model) => model.Definition.Graphs.ContainsKey(WellKnown.PredictMaskedGraph) || IsCausal(model.Definition);

    public ITaskClient Create(TaskModel model)
        => model.Definition.Graphs.ContainsKey(WellKnown.PredictMaskedGraph) ? new BioSequenceModelClient(model) : new CausalBioSequenceModelClient(model);

    private static bool IsCausal(ModelDefinition def)
        => def.Graphs.ContainsKey(WellKnown.DecodeGraph) && def.SourceMetadata.TryGetValue(CanonicalKeys.BioSequenceAlphabet, out var alphabet) && alphabet is string;
}
