namespace Sharplight.Studio.Models;

/// <summary>What the Bio page does with a sequence.</summary>
internal enum BioMode
{
    /// <summary>The sequence embedding (mean and per residue).</summary>
    Embed,

    /// <summary>The masked-LM prediction: the most likely residue and the probabilities at every position.</summary>
    Predict,

    /// <summary>Zero-shot variant effect scores: a list of variants or every single substitution.</summary>
    Scan,

    /// <summary>The residue-residue contact map (models with a contact head, <see cref="Sharplight.Bio.IBioSequenceModel.PredictsContacts"/>).</summary>
    Contacts,

    /// <summary>The 3D structure (protein structure models, ESMFold: <see cref="Sharplight.Bio.IProteinStructurePredictor"/>).</summary>
    Structure,

    /// <summary>The sequence's log-likelihood under a causal model (<see cref="Sharplight.Bio.IBioSequenceModel.IsCausal"/>: Evo).</summary>
    Likelihood,
}
