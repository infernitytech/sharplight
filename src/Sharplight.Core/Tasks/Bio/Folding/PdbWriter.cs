using System.Globalization;
using System.Text;

namespace Sharplight.Bio;

/// <summary>
/// Writes a single-chain protein as a PDB string, byte for byte what transformers' openfold <c>protein.to_pdb</c> writes for a protein without
/// chain indices (a <c>PARENT N/A</c> header, one ATOM line per atom with mask at least 0.5, a TER line and END).
/// </summary>
internal static class PdbWriter
{
    /// <summary>Writes the structure as PDB text with newline-separated lines and a trailing newline.</summary>
    /// <param name="restypes">Residue type indices (0..20, 20 writes UNK), one per residue.</param>
    /// <param name="atom37Positions">Atom positions in angstrom, shape [L, 37, 3].</param>
    /// <param name="atom37Mask">Atom existence mask, shape [L, 37]; atoms below 0.5 are skipped.</param>
    /// <param name="bFactors">Per-atom B-factors (ESMFold writes pLDDT), shape [L, 37].</param>
    /// <param name="residueNumbers">Residue numbers as written, one per residue.</param>
    /// <param name="chain">The chain identifier.</param>
    /// <returns>The PDB text.</returns>
    public static string Write(
        ReadOnlySpan<int> restypes,
        ReadOnlySpan<float> atom37Positions,
        ReadOnlySpan<float> atom37Mask,
        ReadOnlySpan<float> bFactors,
        ReadOnlySpan<int> residueNumbers,
        char chain = 'A')
    {
        int n = restypes.Length;
        int atomCount = ResidueConstants.AtomTypes.Length;
        if (atom37Positions.Length != n * atomCount * 3 || atom37Mask.Length != n * atomCount || bFactors.Length != n * atomCount || residueNumbers.Length != n)
        {
            throw new ArgumentException("Inputs do not match the number of residues.");
        }

        CultureInfo ci = CultureInfo.InvariantCulture;
        StringBuilder sb = new();
        sb.Append("PARENT N/A\n");
        int serial = 1;
        for (int i = 0; i < n; i++)
        {
            if (restypes[i] < 0 || restypes[i] >= ResidueConstants.RestypeCount)
            {
                throw new ArgumentException("Invalid aatypes.");
            }

            string resName = ResidueConstants.ResidueNames3[restypes[i]];
            for (int a = 0; a < atomCount; a++)
            {
                if (atom37Mask[i * atomCount + a] < 0.5f)
                {
                    continue;
                }

                string atomName = ResidueConstants.AtomTypes[a];
                string name = atomName.Length == 4 ? atomName : " " + atomName;
                int p = (i * atomCount + a) * 3;
                sb.Append("ATOM  ")
                    .Append(serial.ToString(ci).PadLeft(5)).Append(' ')
                    .Append(name.PadRight(4)).Append(' ')
                    .Append(resName.PadLeft(3)).Append(' ').Append(chain)
                    .Append(residueNumbers[i].ToString(ci).PadLeft(4)).Append("    ")
                    .Append(Fixed(atom37Positions[p], 8, ci))
                    .Append(Fixed(atom37Positions[p + 1], 8, ci))
                    .Append(Fixed(atom37Positions[p + 2], 8, ci))
                    .Append("  1.00")
                    .Append(Fixed(bFactors[i * atomCount + a], 6, ci))
                    .Append("          ")
                    .Append(atomName[0].ToString().PadLeft(2)).Append("  \n");
                serial++;
            }
        }

        if (n > 0)
        {
            sb.Append("TER   ").Append(serial.ToString(ci).PadLeft(5)).Append("      ")
                .Append(ResidueConstants.ResidueNames3[restypes[n - 1]].PadLeft(3)).Append(' ').Append(chain)
                .Append(residueNumbers[n - 1].ToString(ci).PadLeft(4)).Append('\n');
        }

        sb.Append("END\n");
        return sb.ToString();
    }

    private static string Fixed(float value, int width, CultureInfo ci) => ((double)value).ToString("F" + (width == 8 ? "3" : "2"), ci).PadLeft(width);
}
