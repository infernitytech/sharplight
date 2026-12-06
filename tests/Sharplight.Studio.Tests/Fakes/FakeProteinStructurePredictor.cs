using Sharplight.Bio;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// An ESMFold-shaped structure predictor with checkable outputs: residue i folds into an α-helix (Cα at (2.3 cos(100° i), 2.3 sin(100° i), 1.5 i) Å,
/// N and C beside it), every atom of residue i has pLDDT <see cref="PlddtOf"/>(i) (cycling through AlphaFold's four bands), the aligned error of
/// (i, j) is |i − j| Å and the pTM is <see cref="Ptm"/>. The structure is a real <see cref="ProteinStructure"/>, so <see cref="ProteinStructure.ToPdb"/>
/// is the engine's writer. It records the calls.
/// </summary>
internal sealed class FakeProteinStructurePredictor : IProteinStructurePredictor
{
    /// <summary>The pTM of every structure.</summary>
    public const float Ptm = 0.75f;

    private const int Slots = 37;

    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.ProteinStructure, "fake-esmfold", "esmfold");

    public int MaxSequenceLength { get; set; } = 1022;

    public int DefaultRecycles { get; set; } = 3;

    /// <summary>The sequence and recycles of every prediction.</summary>
    public List<(string Sequence, int? Recycles)> Calls { get; } = [];

    /// <summary>When set, a prediction waits for it and ignores the token (to test cancelling a slow fold).</summary>
    public TaskCompletionSource? Gate { get; set; }

    /// <summary>Structures returned so far (to check that they are disposed).</summary>
    public List<ProteinStructure> Structures { get; } = [];

    /// <summary>The pLDDT of residue <paramref name="i"/>: 95, 85, 75, 65, 55, 45, 35, then again.</summary>
    /// <param name="i">The 0-based residue.</param>
    public static float PlddtOf(int i) => 95 - (10 * (i % 7));

    /// <summary>The Cα of residue <paramref name="i"/> in Å.</summary>
    /// <param name="i">The 0-based residue.</param>
    public static (float X, float Y, float Z) AlphaCarbon(int i)
    {
        double angle = 100 * i * Math.PI / 180;
        return ((float)(2.3 * Math.Cos(angle)), (float)(2.3 * Math.Sin(angle)), 1.5f * i);
    }

    public async Task<ProteinStructure> PredictStructureAsync(string sequence, ProteinStructureOptions? options = null, CancellationToken cancellationToken = default)
    {
        Calls.Add((sequence, options?.Recycles));
        if (Gate is { } gate)
        {
            await gate.Task.ConfigureAwait(false);
        }

        string residues = sequence.ToUpperInvariant();
        int n = residues.Length;
        var positions = new float[n * Slots * 3];
        var mask = new float[n * Slots];
        var plddt = new float[n * Slots];
        var alignedError = new float[n * n];
        for (int i = 0; i < n; i++)
        {
            var (x, y, z) = AlphaCarbon(i);
            for (int slot = 0; slot < 3; slot++)
            {
                // N, CA, C: the backbone atoms every residue has.
                int at = ((i * Slots) + slot) * 3;
                positions[at] = x + (slot - 1) * 0.5f;
                positions[at + 1] = y;
                positions[at + 2] = z;
                mask[(i * Slots) + slot] = 1;
            }

            for (int slot = 0; slot < Slots; slot++)
            {
                plddt[(i * Slots) + slot] = PlddtOf(i);
            }

            for (int j = 0; j < n; j++)
            {
                alignedError[(i * n) + j] = Math.Abs(i - j);
            }
        }

        var structure = new ProteinStructure(residues, PooledBuffer<float>.FromArray(positions), PooledBuffer<float>.FromArray(mask),
            PooledBuffer<float>.FromArray(plddt), PooledBuffer<float>.FromArray(alignedError), Ptm);
        Structures.Add(structure);
        return structure;
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
