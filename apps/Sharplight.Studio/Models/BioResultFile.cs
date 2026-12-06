using System.Globalization;
using System.Text;

namespace Sharplight.Studio.Models;

/// <summary>
/// A result of the Bio page as it stores and exports it (<c>bio.json</c> of a run): the sequence, the mode and that mode's output — the mean embedding,
/// the per-position probabilities over <see cref="Letters"/> or the variant scores (with the positions × letters grid of a full single-substitution
/// scan) or the residue × residue contact map — with the CSV renderings. The per-residue embedding matrix is stored beside it as <c>residues.npy</c>,
/// the contact map as <c>contacts.npy</c> (<see cref="Contacts"/> is not part of the JSON). A predicted structure keeps its per-residue pLDDT, pTM and
/// mean pLDDT in the JSON; the PDB file is stored as <c>structure.pdb</c> (the Cα trace is read back from it) and the predicted aligned error as <c>pae.npy</c>.
/// </summary>
internal sealed class BioResultFile
{
    /// <summary>What was run.</summary>
    public BioMode Mode { get; set; }

    /// <summary>The FASTA header of the input, or empty.</summary>
    public string Name { get; set; } = "";

    /// <summary>The sequence that was run (whitespace removed; mask tokens kept).</summary>
    public string Sequence { get; set; } = "";

    /// <summary>The input's residue tokens (a letter, or a token such as <c>&lt;mask&gt;</c>), one per position.</summary>
    public List<string> Residues { get; set; } = [];

    /// <summary>The model's alphabet (<c>protein</c>, <c>dna</c>, <c>rna</c>).</summary>
    public string Alphabet { get; set; } = "protein";

    /// <summary>The letters of the probability and score columns (the 20 standard amino acids of a protein model).</summary>
    public List<string> Letters { get; set; } = [];

    /// <summary>Embed: floats per vector.</summary>
    public int EmbeddingLength { get; set; }

    /// <summary>Embed: the mean over the residues.</summary>
    public float[]? Mean { get; set; }

    /// <summary>Predict: the most likely residue at every position.</summary>
    public string? MostLikely { get; set; }

    /// <summary>Predict: per position the probabilities of <see cref="Letters"/>.</summary>
    public List<float[]>? Probabilities { get; set; }

    /// <summary>Scan: how the scores were read.</summary>
    public string? Method { get; set; }

    /// <summary>Scan: the variants and their scores, in input order (every substitution for a full scan).</summary>
    public List<BioVariantRecord>? Variants { get; set; }

    /// <summary>Scan of every single substitution: per position the scores of <see cref="Letters"/> (0 at the wild type), null where the wild type is not one of them.</summary>
    public List<float?[]?>? Grid { get; set; }

    /// <summary>Contacts: the L × L contact probabilities, row-major (L = <see cref="Residues"/>.Count); stored as <c>contacts.npy</c>, not in the JSON.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public float[]? Contacts { get; set; }

    /// <summary>The likelihood: Σ log p(token | the tokens before it) over the scored tokens (natural log).</summary>
    public double? LogLikelihood { get; set; }

    /// <summary>The likelihood: the tokens scored (all but the first).</summary>
    public int ScoredTokens { get; set; }

    /// <summary>The mean log-probability per scored token (0 when none is scored).</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public double MeanLogLikelihood => ScoredTokens == 0 ? 0 : (LogLikelihood ?? 0) / ScoredTokens;

    /// <summary>The likelihood as CSV: <c>name,tokens,scored_tokens,log_likelihood,mean_log_likelihood</c>.</summary>
    public string LikelihoodCsv()
        => "name,tokens,scored_tokens,log_likelihood,mean_log_likelihood\n"
           + $"{Escape(Name)},{Residues.Count.ToString(CultureInfo.InvariantCulture)},{ScoredTokens.ToString(CultureInfo.InvariantCulture)},"
           + $"{(LogLikelihood ?? 0).ToString("R", CultureInfo.InvariantCulture)},{MeanLogLikelihood.ToString("R", CultureInfo.InvariantCulture)}\n";

    /// <summary>Structure: the trunk recycles of the prediction.</summary>
    public int? Recycles { get; set; }

    /// <summary>Structure: the predicted TM score (0-1).</summary>
    public float? Ptm { get; set; }

    /// <summary>Structure: the mean pLDDT (0-100) over every atom.</summary>
    public float? MeanPlddt { get; set; }

    /// <summary>Structure: the pLDDT (0-100) of each residue (its Cα atom).</summary>
    public float[]? Plddt { get; set; }

    /// <summary>Structure: the PDB file; stored as <c>structure.pdb</c>, not in the JSON.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public string? Pdb { get; set; }

    /// <summary>Structure: the Cα coordinates in Å, x y z per residue (read from <see cref="Pdb"/>); not in the JSON.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public float[]? Trace { get; set; }

    /// <summary>Structure: the L × L predicted aligned error in Å, row-major; stored as <c>pae.npy</c>, not in the JSON.</summary>
    [System.Text.Json.Serialization.JsonIgnore]
    public float[]? AlignedError { get; set; }

    /// <summary>The per-residue pLDDT as CSV: <c>position,residue,plddt</c>, one row per residue (1-based).</summary>
    public string PlddtCsv()
    {
        var text = new StringBuilder("position,residue,plddt\n");
        var plddt = Plddt ?? [];
        for (int p = 0; p < plddt.Length; p++)
        {
            text.Append((p + 1).ToString(CultureInfo.InvariantCulture)).Append(',').Append(Escape(p < Residues.Count ? Residues[p] : ""))
                .Append(',').Append(Number(plddt[p])).Append('\n');
        }

        return text.ToString();
    }

    /// <summary>
    /// Contacts: the <paramref name="count"/> most likely pairs i &lt; j at least <paramref name="separation"/> apart (0-based), most likely first,
    /// ties in position order (6 is the usual contact-precision separation).
    /// </summary>
    /// <param name="count">The pairs to list.</param>
    /// <param name="separation">The smallest j − i.</param>
    public IReadOnlyList<(int I, int J, float Probability)> TopContacts(int count, int separation)
    {
        if (Contacts is not { } map)
        {
            return [];
        }

        int length = Residues.Count;
        var pairs = new List<(int I, int J, float Probability)>();
        for (int i = 0; i < length; i++)
        {
            for (int j = i + separation; j < length; j++)
            {
                if (float.IsFinite(map[(i * length) + j]))
                {
                    pairs.Add((i, j, map[(i * length) + j]));
                }
            }
        }

        return [.. pairs.OrderByDescending(pair => pair.Probability).ThenBy(pair => pair.I).ThenBy(pair => pair.J).Take(count)];
    }

    /// <summary>The contact map as CSV: <c>i,residue_i,j,residue_j,probability</c>, one row per pair i &lt; j (1-based), in row order.</summary>
    public string ContactsCsv()
    {
        var text = new StringBuilder("i,residue_i,j,residue_j,probability\n");
        if (Contacts is not { } map)
        {
            return text.ToString();
        }

        int length = Residues.Count;
        for (int i = 0; i < length; i++)
        {
            for (int j = i + 1; j < length; j++)
            {
                text.Append((i + 1).ToString(CultureInfo.InvariantCulture)).Append(',').Append(Escape(Residues[i])).Append(',')
                    .Append((j + 1).ToString(CultureInfo.InvariantCulture)).Append(',').Append(Escape(Residues[j])).Append(',')
                    .Append(Number(map[(i * length) + j])).Append('\n');
            }
        }

        return text.ToString();
    }

    /// <summary>The 0-based positions of the mask tokens in <see cref="Residues"/>.</summary>
    public IReadOnlyList<int> MaskedPositions(string maskToken)
        => [.. Residues.Select((residue, index) => (residue, index)).Where(pair => pair.residue == maskToken).Select(pair => pair.index)];

    /// <summary>The mean embedding as CSV: a header <c>e0,e1,…</c> and one row of values.</summary>
    public string MeanCsv()
    {
        var mean = Mean ?? [];
        var text = new StringBuilder();
        text.AppendJoin(',', Enumerable.Range(0, mean.Length).Select(index => "e" + index.ToString(CultureInfo.InvariantCulture))).Append('\n');
        text.AppendJoin(',', mean.Select(Number)).Append('\n');
        return text.ToString();
    }

    /// <summary>The mean embedding as one comma-separated line, for the clipboard.</summary>
    public string MeanText() => string.Join(", ", (Mean ?? []).Select(Number));

    /// <summary>The per-residue embeddings as CSV: <c>position,residue,e0,…</c>, one row per residue.</summary>
    /// <param name="rows">The matrix, row-major.</param>
    /// <param name="dimensions">Floats per row.</param>
    public string ResiduesCsv(float[] rows, int dimensions)
    {
        var text = new StringBuilder("position,residue");
        for (int d = 0; d < dimensions; d++)
        {
            text.Append(",e").Append(d.ToString(CultureInfo.InvariantCulture));
        }

        text.Append('\n');
        int count = dimensions == 0 ? 0 : rows.Length / dimensions;
        for (int r = 0; r < count; r++)
        {
            text.Append((r + 1).ToString(CultureInfo.InvariantCulture)).Append(',').Append(Escape(r < Residues.Count ? Residues[r] : ""));
            for (int d = 0; d < dimensions; d++)
            {
                text.Append(',').Append(Number(rows[(r * dimensions) + d]));
            }

            text.Append('\n');
        }

        return text.ToString();
    }

    /// <summary>The prediction as CSV: <c>position,input,most_likely</c> and the probability of every letter (<c>p_A</c>, …).</summary>
    public string PredictionCsv()
    {
        var text = new StringBuilder("position,input,most_likely");
        foreach (string letter in Letters)
        {
            text.Append(",p_").Append(letter);
        }

        text.Append('\n');
        var rows = Probabilities ?? [];
        for (int p = 0; p < rows.Count; p++)
        {
            text.Append((p + 1).ToString(CultureInfo.InvariantCulture)).Append(',').Append(Escape(p < Residues.Count ? Residues[p] : ""))
                .Append(',').Append(MostLikely is { } best && p < best.Length ? best[p] : '?');
            foreach (float value in rows[p])
            {
                text.Append(',').Append(Number(value));
            }

            text.Append('\n');
        }

        return text.ToString();
    }

    /// <summary>
    /// The scores as CSV. A variant list: <c>variant,score</c>; a full scan: <c>variant,position,wild_type,mutant,score</c>, one row per substitution
    /// (the wild type itself left out).
    /// </summary>
    public string ScoresCsv()
    {
        var text = new StringBuilder();
        if (Grid is { } grid)
        {
            text.Append("variant,position,wild_type,mutant,score\n");
            for (int p = 0; p < grid.Count; p++)
            {
                if (grid[p] is not { } row)
                {
                    continue;
                }

                string wild = Residues[p];
                for (int l = 0; l < Letters.Count; l++)
                {
                    if (Letters[l] == wild || row[l] is not { } score)
                    {
                        continue;
                    }

                    string position = (p + 1).ToString(CultureInfo.InvariantCulture);
                    text.Append(wild).Append(position).Append(Letters[l]).Append(',').Append(position).Append(',').Append(wild).Append(',').Append(Letters[l])
                        .Append(',').Append(Number(score)).Append('\n');
                }
            }

            return text.ToString();
        }

        text.Append("variant,score\n");
        foreach (var variant in Variants ?? [])
        {
            text.Append(Escape(variant.Variant)).Append(',').Append(variant.Score.ToString("R", CultureInfo.InvariantCulture)).Append('\n');
        }

        return text.ToString();
    }

    private static string Number(float value) => value.ToString("R", CultureInfo.InvariantCulture);

    private static string Escape(string cell)
        => cell.AsSpan().IndexOfAny(",\"\n") >= 0 ? "\"" + cell.Replace("\"", "\"\"", StringComparison.Ordinal) + "\"" : cell;
}
