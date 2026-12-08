namespace Sharplight.Studio.Controls;

/// <summary>
/// What a <see cref="StructureView"/> draws: the Cα atoms of a predicted protein structure, x y z per residue in Å (row-major, <see cref="Count"/> × 3),
/// with the per-residue confidence (pLDDT, 0-100) that colours them and the residue letters for the tool tip.
/// </summary>
/// <param name="Positions">The Cα coordinates in Å, x y z per residue.</param>
/// <param name="Plddt">The pLDDT of each residue.</param>
/// <param name="Residues">The residue letters.</param>
internal sealed record StructureTrace(float[] Positions, float[] Plddt, IReadOnlyList<string> Residues)
{
    /// <summary>Number of residues.</summary>
    public int Count => Positions.Length / 3;
}
