using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// Protein structure prediction from a single sequence (kind <see cref="Models.ModelKinds.ProteinStructure"/>: ESMFold). The protein language model
/// runs as a graph on the model's devices (the <see cref="Models.WellKnown.PredictStructureGraph"/>); the folding trunk, the structure module and the
/// confidence heads run on the host CPU. The result holds the coordinates of every heavy atom (AlphaFold's 37 atom slots per residue), the
/// per-residue confidence (pLDDT), the pTM score and the predicted aligned error, and writes a PDB file. Follows the task-client pattern of every
/// model kind (<see cref="ITaskClient"/>); requests are serialized.
/// </summary>
/// <example>
/// <code>
/// services.AddProteinStructurePredictor(o => { o.ModelPath = "facebook/esmfold_v1"; o.Devices = [slot]; });
/// var esmfold = provider.GetRequiredService&lt;IProteinStructurePredictor&gt;();
/// using var structure = await esmfold.PredictStructureAsync("MKTAYIAKQRQISFVKSHFSRQ");
/// File.WriteAllText("prediction.pdb", structure.ToPdb());
/// </code>
/// </example>
public interface IProteinStructurePredictor : ITaskClient
{
    /// <summary>Longest sequence in residues: the language model's limit (two tokens less for its start and end tokens), at most <see cref="TaskLoadOptions.MaxBatchTokens"/> − 2.</summary>
    public int MaxSequenceLength { get; }

    /// <summary>Trunk recycles the model runs by default (<see cref="ProteinStructureOptions.Recycles"/>).</summary>
    public int DefaultRecycles { get; }

    /// <summary>
    /// Predicts the structure of <paramref name="sequence"/>. Time and memory grow with the cube and the square of its length: the folding trunk
    /// holds L × L × 128 pair features and runs triangle updates over every residue triple on the host.
    /// </summary>
    /// <param name="sequence">The sequence as one-letter amino acid codes (case-insensitive, whitespace ignored; letters outside the 20 standard residues fold as unknown residues).</param>
    /// <param name="options">The number of recycles, or <see langword="null"/> for the model's default.</param>
    /// <param name="cancellationToken">Cancels the request (also between trunk blocks).</param>
    /// <returns>The structure; dispose it to return its buffers.</returns>
    /// <exception cref="ArgumentException">The sequence is empty or longer than <see cref="MaxSequenceLength"/>.</exception>
    public Task<ProteinStructure> PredictStructureAsync(string sequence, ProteinStructureOptions? options = null, CancellationToken cancellationToken = default);
}
