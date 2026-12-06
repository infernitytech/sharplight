namespace Sharplight.AspNetCore;

/// <summary>
/// Limits of the biological sequence endpoints <c>/v1/bio/embeddings</c>, <c>/v1/bio/predict</c>, <c>/v1/bio/variants</c>, <c>/v1/bio/contacts</c>, <c>/v1/bio/likelihood</c> and <c>/v1/bio/structure</c> (<c>BioSequenceApi</c>). Register an instance in
/// the container to change them; the defaults apply otherwise.
/// </summary>
public sealed class BioSequenceApiOptions
{
    /// <summary>Most sequences in one <c>/v1/bio/embeddings</c> or <c>/v1/bio/likelihood</c> request (they run in one batch).</summary>
    public int MaxSequences { get; set; } = 256;

    /// <summary>Most variants in one <c>/v1/bio/variants</c> request (masked marginals run one model pass per distinct substituted position).</summary>
    public int MaxVariants { get; set; } = 4096;

    /// <summary>Largest <c>top_k</c> of <c>/v1/bio/predict</c> (residues listed per position).</summary>
    public int MaxTopK { get; set; } = 32;

    /// <summary>Largest <c>top</c> of <c>/v1/bio/contacts</c> (most likely residue pairs listed).</summary>
    public int MaxTopContacts { get; set; } = 10_000;

    /// <summary>
    /// Longest sequence <c>/v1/bio/structure</c> folds, in residues (the model's own limit applies too: ESMFold 1022). Folding time grows with the
    /// cube of the length (ESMFold on the CPU: ~2 s per trunk pass at 72 residues, ~13 s at 256), so lower it on shared servers.
    /// </summary>
    public int MaxStructureResidues { get; set; } = 1022;

    /// <summary>Largest <c>recycles</c> of <c>/v1/bio/structure</c> (each recycle is one more folding-trunk pass).</summary>
    public int MaxRecycles { get; set; } = 12;

    /// <summary>Largest accepted request body.</summary>
    public long MaxRequestBodyBytes { get; set; } = 16 * 1024 * 1024;
}
