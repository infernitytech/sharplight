using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Recognizes nucleotide language models by their vocabulary (vocab.txt, else tokenizer.json's <c>model.vocab</c>): every entry that is not a
/// special token (<c>[CLS]</c>, <c>&lt;mask&gt;</c>, ...) is a run of nucleotide letters — A, C, G, T (DNA) or U (RNA), plus N. Covers the
/// Nucleotide Transformer's 6-mers with single-letter tails, DNABERT's k-mers and DNABERT-2's BPE pieces. A vocabulary of k-mers of one length
/// k &gt; 1 only (DNABERT) reads overlapping k-mers: <see cref="CanonicalKeys.BioSequenceKmer"/>.
/// </summary>
internal static class HfBioAlphabet
{
    /// <summary>Fewest nucleotide entries a vocabulary needs to count as a nucleotide vocabulary.</summary>
    private const int MinimumEntries = 4;

    /// <summary>Sets <see cref="CanonicalKeys.BioSequenceAlphabet"/> (and <see cref="CanonicalKeys.BioSequenceKmer"/>) when the vocabulary is a nucleotide one.</summary>
    /// <param name="md">The hyper-parameters being mapped.</param>
    /// <param name="directory">The checkpoint directory.</param>
    /// <returns>Whether the vocabulary is a nucleotide vocabulary.</returns>
    public static bool AddNucleotide(IDictionary<string, object> md, string directory)
    {
        var (alphabet, kmer) = FromDirectory(directory);
        if (alphabet is null)
        {
            return false;
        }

        md[CanonicalKeys.BioSequenceAlphabet] = alphabet;
        if (kmer > 1)
        {
            md[CanonicalKeys.BioSequenceKmer] = kmer;
        }

        return true;
    }

    /// <summary>The nucleotide alphabet of the checkpoint in <paramref name="directory"/>, see <see cref="Detect(IEnumerable{string})"/>.</summary>
    /// <param name="directory">The checkpoint directory.</param>
    public static (string? Alphabet, int Kmer) FromDirectory(string directory) => Detect(ReadVocabulary(directory));

    /// <summary>The nucleotide alphabet ("dna" / "rna", or null) and, when every entry has the same length, that length (else 0).</summary>
    /// <param name="vocabulary">The vocabulary entries.</param>
    internal static (string? Alphabet, int Kmer) Detect(IEnumerable<string> vocabulary)
    {
        int entries = 0;
        int length = -1;
        bool t = false;
        bool u = false;
        foreach (string entry in vocabulary)
        {
            if (entry.Length == 0 || IsSpecial(entry))
            {
                continue;
            }

            foreach (char c in entry)
            {
                switch (c)
                {
                    case 'A' or 'C' or 'G' or 'N':
                        break;
                    case 'T':
                        t = true;
                        break;
                    case 'U':
                        u = true;
                        break;
                    default:
                        return (null, 0);
                }
            }

            entries++;
            length = length == -1 || length == entry.Length ? entry.Length : 0;
        }

        if (entries < MinimumEntries || t == u)
        {
            return (null, 0);
        }

        return (t ? "dna" : "rna", Math.Max(length, 0));
    }

    private static bool IsSpecial(string entry)
        => entry.Length > 2 && (entry[0] == '[' && entry[^1] == ']' || entry[0] == '<' && entry[^1] == '>');

    private static IEnumerable<string> ReadVocabulary(string directory)
    {
        string vocab = Path.Combine(directory, "vocab.txt");
        if (File.Exists(vocab))
        {
            return File.ReadAllLines(vocab).Select(line => line.Trim());
        }

        string tokenizer = Path.Combine(directory, "tokenizer.json");
        if (!File.Exists(tokenizer))
        {
            return [];
        }

        using var document = JsonDocument.Parse(File.ReadAllBytes(tokenizer));
        if (!document.RootElement.TryGetProperty("model", out var model) || !model.TryGetProperty("vocab", out var entries))
        {
            return [];
        }

        return entries.ValueKind switch
        {
            JsonValueKind.Object => [.. entries.EnumerateObject().Select(p => p.Name)],
            JsonValueKind.Array => [.. entries.EnumerateArray().Select(e => e.ValueKind == JsonValueKind.Array ? e[0].GetString() ?? "" : e.GetString() ?? "")],
            _ => [],
        };
    }
}
