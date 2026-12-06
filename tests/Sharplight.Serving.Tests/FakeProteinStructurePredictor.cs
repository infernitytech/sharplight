using Sharplight.Bio;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A protein structure predictor for <c>/v1/bio/structure</c>: an ideal helix (Cα i at (2.3 cos 100°·i, 2.3 sin 100°·i, 1.5 i), the residue's other
/// atom slots beside it), pLDDT 90 − i of every atom of residue i, predicted aligned error |i − j| + 1, pTM 0.5 + recycles / 100. It records the
/// sequences and recycles of every call and refuses sequences longer than <see cref="MaxSequenceLength"/> with the client's message.
/// </summary>
internal sealed class FakeProteinStructurePredictor : IProteinStructurePredictor
{
    private const int Slots = 37;

    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.ProteinStructure, "fake-esmfold", "esmfold");

    public int MaxSequenceLength { get; set; } = 64;

    public int DefaultRecycles => 3;

    /// <summary>The sequence and the recycles (null for the default) of every call.</summary>
    public List<(string Sequence, int? Recycles)> Calls { get; } = [];

    public Task<ProteinStructure> PredictStructureAsync(string sequence, ProteinStructureOptions? options = null, CancellationToken cancellationToken = default)
    {
        string residues = string.Concat(sequence.Where(c => !char.IsWhiteSpace(c))).ToUpperInvariant();
        if (residues.Length > MaxSequenceLength)
        {
            throw new ArgumentException($"The sequence has {residues.Length} residues; the model accepts at most {MaxSequenceLength}.", nameof(sequence));
        }

        Calls.Add((residues, options?.Recycles));
        int n = residues.Length;
        var positions = new float[n * Slots * 3];
        var mask = new float[n * Slots];
        var plddt = new float[n * Slots];
        var pae = new float[n * n];
        for (int i = 0; i < n; i++)
        {
            double angle = i * 100.0 * Math.PI / 180.0;
            for (int slot = 0; slot < Slots; slot++)
            {
                int atom = (i * Slots) + slot;
                // N, CA, C, CB, O: a backbone (glycine has no CB, but the mask only needs to be plausible for the PDB writer's atom names).
                mask[atom] = slot is 0 or 1 or 2 or 4 ? 1 : 0;
                plddt[atom] = 90 - i;
                positions[(atom * 3) + 0] = (float)(2.3 * Math.Cos(angle)) + (slot == 1 ? 0 : 0.5f * slot);
                positions[(atom * 3) + 1] = (float)(2.3 * Math.Sin(angle));
                positions[(atom * 3) + 2] = (float)(1.5 * i);
            }

            for (int j = 0; j < n; j++)
            {
                pae[(i * n) + j] = Math.Abs(i - j) + 1;
            }
        }

        float ptm = 0.5f + ((options?.Recycles ?? DefaultRecycles) / 100f);
        return Task.FromResult(new ProteinStructure(residues, PooledBuffer<float>.FromArray(positions), PooledBuffer<float>.FromArray(mask),
            PooledBuffer<float>.FromArray(plddt), PooledBuffer<float>.FromArray(pae), ptm));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
