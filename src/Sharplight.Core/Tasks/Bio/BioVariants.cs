using System.Globalization;

namespace Sharplight.Bio;

/// <summary>Parses variant notation (<c>K2R</c>, <c>A4G:Y5F</c>) into substitutions with 0-based positions.</summary>
internal static class BioVariants
{
    /// <summary>One substitution: the 0-based position, the wild-type letter and the mutant letter.</summary>
    internal readonly record struct Substitution(int Position, char WildType, char Mutant);

    /// <summary>The substitutions of <paramref name="variant"/>.</summary>
    /// <exception cref="FormatException">The text is not wild-type letter, 1-based position, mutant letter (joined by <c>:</c>).</exception>
    public static Substitution[] Parse(string variant)
    {
        ArgumentNullException.ThrowIfNull(variant);
        var parts = variant.Split(':', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length == 0)
        {
            throw new FormatException($"Variant '{variant}' has no substitution (expected e.g. K2R or A4G:Y5F).");
        }

        var result = new Substitution[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            string part = parts[i];
            if (part.Length < 3 || !char.IsLetter(part[0]) || !char.IsLetter(part[^1])
                || !int.TryParse(part.AsSpan(1, part.Length - 2), NumberStyles.None, CultureInfo.InvariantCulture, out int position) || position < 1)
            {
                throw new FormatException($"Substitution '{part}' of variant '{variant}' is not wild-type letter, 1-based position, mutant letter (e.g. K2R).");
            }

            result[i] = new Substitution(position - 1, part[0], part[^1]);
        }

        return result;
    }
}
