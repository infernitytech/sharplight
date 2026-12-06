using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// Caduceus DNA language models (canonical arch <c>caduceus</c>, kind <see cref="ModelKinds.BioSequence"/>; kuleshov-group/caduceus-ps_* and
/// caduceus-ph_*): bidirectional, reverse-complement equivariant Mamba encoders with a masked-LM head. Builds <see cref="WellKnown.PredictMaskedGraph"/>
/// (see <see cref="CaduceusGraph"/>), run by <see cref="Bio.IBioSequenceModel"/>.
/// </summary>
/// <remarks>
/// Hyper-parameters (<c>caduceus.*</c>): <c>layer_count</c>, <c>hidden_size</c> (d_model), <c>norm_eps</c>, <c>ssm.conv_kernel</c>, <c>bidirectional</c>
/// (default true), <c>bidirectional.strategy</c> (<c>add</c> or <c>ew_multiply</c>), <c>rcps</c> (reverse-complement parameter sharing), <c>complement_map</c>
/// (int[], the complement of every token id; RCPS only) and <c>context_length</c>; <see cref="CanonicalKeys.BioSequenceAlphabet"/> is "dna". Weights:
/// <c>token_embedding.weight</c> [V, d_model] (also the masked-LM head), per layer <c>layers.N.input_norm.weight</c>, the forward Mamba-1 mixer
/// <c>layers.N.ssm.*</c> (the names of <see cref="Mamba1Layer"/>) and the reverse one <c>layers.N.ssm_rev.*</c> without projections (it shares
/// <c>ssm.in.weight</c> / <c>ssm.out.weight</c>), and <c>output_norm.weight</c>. The hidden state of an RCPS model is 2·d_model wide.
/// </remarks>
internal sealed class CaduceusAdapter : IModelAdapter
{
    /// <inheritdoc/>
    public string Name => "Caduceus DNA language model";

    /// <inheritdoc/>
    public IReadOnlyList<string> Architectures => [CaduceusParameters.Architecture];

    /// <inheritdoc/>
    public ModelDefinition Build(ModelSourceSet sources, AdapterOptions options)
    {
        var src = sources.Primary;
        var p = CaduceusParameters.From(src);
        long vocabulary = src.Weight("token_embedding.weight")!.Shape[0].Fixed;
        var graph = CaduceusGraph.Build(src, p, out var states);
        var description = new ModelDescription
        {
            Kind = ModelKinds.BioSequence,
            Components =
            [
                new ModelComponent { Role = ModelComponentRoles.Encoder, Graphs = [WellKnown.PredictMaskedGraph], WeightPrefixes = [""] },
            ],
        };
        return new ModelDefinition
        {
            Architecture = src.Architecture,
            Name = src.Get(CanonicalKeys.Name, src.Architecture),
            Weights = src.Weights,
            Graphs = new Dictionary<string, ComputeGraph>(StringComparer.Ordinal) { [WellKnown.PredictMaskedGraph] = graph },
            States = states,
            Properties = new Dictionary<string, object>
            {
                [WellKnown.VocabSize] = (int)vocabulary,
                [WellKnown.ContextLength] = p.ContextLength,
                [WellKnown.EmbeddingLength] = p.ReverseComplement ? 2 * p.HiddenSize : p.HiddenSize,
                ["n_layer"] = p.LayerCount,
            },
            SourceMetadata = src.Metadata,
            OwnedResources = src.OwnedResources,
            Description = description,
        };
    }
}
