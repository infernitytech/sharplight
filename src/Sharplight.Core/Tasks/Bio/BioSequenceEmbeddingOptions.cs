namespace Sharplight.Bio;

/// <summary>Options of <see cref="IBioSequenceModel.EmbedAsync"/>.</summary>
public sealed class BioSequenceEmbeddingOptions
{
    /// <summary>Whether each embedding also carries one vector per residue (<see cref="BioSequenceEmbedding.Residues"/>). Default false.</summary>
    public bool IncludeResidues { get; set; }
}
