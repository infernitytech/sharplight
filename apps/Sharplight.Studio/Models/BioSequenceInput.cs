using System.Text;

namespace Sharplight.Studio.Models;

/// <summary>
/// Reads the Bio page's sequence input: plain residue letters or FASTA (the first record is taken, its header is the name, <c>;</c> comment lines are
/// skipped). Whitespace and a trailing stop <c>*</c> are removed and letters upper-cased; tokens in angle brackets (<c>&lt;mask&gt;</c>) are kept as written.
/// </summary>
internal static class BioSequenceInput
{
    /// <summary>The name (FASTA header, or empty) and the cleaned sequence of <paramref name="text"/>.</summary>
    /// <param name="text">The pasted or loaded text.</param>
    public static (string Name, string Sequence) Parse(string text)
    {
        string name = "";
        var sequence = new StringBuilder();
        bool inRecord = false;
        foreach (string raw in text.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            if (line.StartsWith('>'))
            {
                if (inRecord)
                {
                    break;   // the second record
                }

                inRecord = true;
                name = line[1..].Trim();
                continue;
            }

            if (line.StartsWith(';'))
            {
                continue;
            }

            sequence.Append(line);
        }

        return (name, Clean(sequence.ToString()));
    }

    /// <summary>Removes whitespace and a trailing <c>*</c>, upper-cases letters outside angle brackets.</summary>
    /// <param name="sequence">The sequence.</param>
    public static string Clean(string sequence)
    {
        var text = new StringBuilder(sequence.Length);
        bool inToken = false;
        foreach (char c in sequence)
        {
            if (char.IsWhiteSpace(c))
            {
                continue;
            }

            inToken = c == '<' || (inToken && c != '>');
            text.Append(inToken || c == '>' ? c : char.ToUpperInvariant(c));
        }

        while (text.Length > 0 && text[^1] == '*')
        {
            text.Length--;
        }

        return text.ToString();
    }

    /// <summary>The residue tokens of a cleaned sequence: every letter on its own, every <c>&lt;…&gt;</c> token whole.</summary>
    /// <param name="sequence">The cleaned sequence.</param>
    public static List<string> Residues(string sequence)
    {
        var residues = new List<string>(sequence.Length);
        for (int i = 0; i < sequence.Length; i++)
        {
            int close = sequence[i] == '<' ? sequence.IndexOf('>', i) : -1;
            if (close > i)
            {
                residues.Add(sequence[i..(close + 1)]);
                i = close;
            }
            else
            {
                residues.Add(sequence[i].ToString());
            }
        }

        return residues;
    }

    /// <summary>
    /// The variants of the variant box: separated by whitespace, commas or semicolons (a variant's substitutions are joined by <c>:</c>, as in <c>A4G:Y5F</c>).
    /// </summary>
    /// <param name="text">The text.</param>
    public static List<string> Variants(string text)
        => [.. text.Split([' ', '\t', '\r', '\n', ',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)];

    /// <summary>The letters of the probability and score columns for <paramref name="alphabet"/>, those in <paramref name="vocabulary"/> (all when it is empty).</summary>
    /// <param name="alphabet">The model's alphabet.</param>
    /// <param name="vocabulary">The model's vocabulary.</param>
    public static List<string> Letters(string alphabet, IReadOnlyCollection<string> vocabulary)
    {
        string letters = alphabet switch
        {
            "dna" => "ACGT",
            "rna" => "ACGU",
            _ => "ACDEFGHIKLMNPQRSTVWY",   // the 20 standard amino acids
        };
        return [.. letters.Select(letter => letter.ToString()).Where(letter => vocabulary.Count == 0 || vocabulary.Contains(letter))];
    }
}
