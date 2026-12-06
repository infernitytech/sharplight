using System.Globalization;

namespace Sharplight.Studio.Models;

/// <summary>
/// Reads the Cα trace back from a PDB file (the Bio page's stored <c>structure.pdb</c>): the coordinates of every <c>ATOM</c> record named <c>CA</c>
/// of the first model, in file order. Only the fixed columns of the format are read (atom name 13-16, x 31-38, y 39-46, z 47-54).
/// </summary>
internal static class PdbAlphaCarbons
{
    /// <summary>The Cα coordinates in Å, x y z per residue, in file order.</summary>
    /// <param name="pdb">The PDB text.</param>
    /// <exception cref="InvalidDataException">A Cα record has no readable coordinates.</exception>
    public static float[] Read(string pdb)
    {
        var values = new List<float>();
        foreach (string line in pdb.Split('\n'))
        {
            if (line.StartsWith("ENDMDL", StringComparison.Ordinal))
            {
                break;
            }

            if (!line.StartsWith("ATOM", StringComparison.Ordinal) || line.Length < 54 || line.AsSpan(12, 4).Trim() is not "CA")
            {
                continue;
            }

            for (int column = 30; column < 54; column += 8)
            {
                if (!float.TryParse(line.AsSpan(column, 8), NumberStyles.Float, CultureInfo.InvariantCulture, out float value))
                {
                    throw new InvalidDataException($"The PDB line '{line.TrimEnd()}' has no readable coordinates.");
                }

                values.Add(value);
            }
        }

        return [.. values];
    }
}
