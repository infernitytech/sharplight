using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Sharplight.Bench.GraphStats;

/// <summary>Writes the result rows as TSV, markdown and JSON.</summary>
internal static class Report
{
    private static readonly string[] s_header = ["model", "importer", "nodes_import", "nodes_optimized", "kernels_import", "kernels_optimized", "top_ops_import", "top_ops_optimized"];

    /// <summary>The TSV: a header and one row per measured model.</summary>
    public static string Tsv(IEnumerable<ModelStats> rows, int top)
    {
        var sb = new StringBuilder().AppendJoin('\t', s_header).Append('\n');
        foreach (var row in rows.Where(r => r.Import is not null))
        {
            sb.AppendJoin('\t', Cells(row, top)).Append('\n');
        }

        return sb.ToString();
    }

    /// <summary>The markdown table, followed by the skipped models.</summary>
    public static string Markdown(IReadOnlyList<ModelStats> rows, int top)
    {
        var sb = new StringBuilder();
        sb.Append("| ").AppendJoin(" | ", s_header).Append(" |\n|").Append(string.Concat(Enumerable.Repeat("---|", s_header.Length))).Append('\n');
        foreach (var row in rows.Where(r => r.Import is not null))
        {
            sb.Append("| ").AppendJoin(" | ", Cells(row, top)).Append(" |\n");
        }

        var skipped = rows.Where(r => r.Import is null).ToList();
        if (skipped.Count > 0)
        {
            sb.Append("\nSkipped:\n\n");
            foreach (var row in skipped)
            {
                sb.Append("- ").Append(row.Name).Append(": ").Append(row.Skipped).Append('\n');
            }
        }

        return sb.ToString();
    }

    /// <summary>The JSON array of all rows (input of <c>--merge</c>).</summary>
    public static string ToJson(IEnumerable<ModelStats> rows) => JsonSerializer.Serialize(rows, Json.Options);

    /// <summary>Reads rows written by <see cref="ToJson"/>.</summary>
    public static List<ModelStats> FromJson(string path)
        => JsonSerializer.Deserialize<List<ModelStats>>(File.ReadAllText(path), Json.Options) ?? [];

    /// <summary>Two runs side by side: nodes and kernels of the optimized graph, before and after.</summary>
    public static string Merge(IReadOnlyList<ModelStats> before, IReadOnlyList<ModelStats> after)
    {
        var sb = new StringBuilder();
        sb.Append("| model | nodes import | nodes opt before | nodes opt after | kernels import | kernels opt before | kernels opt after | top ops after |\n|---|---|---|---|---|---|---|---|\n");
        var afterByName = after.ToDictionary(r => r.Name);
        foreach (var b in before.Where(r => r.Import is not null))
        {
            afterByName.TryGetValue(b.Name, out var a);
            sb.Append("| ").AppendJoin(" | ", b.Name, N(b.Import!.Nodes), N(b.Optimized!.Nodes), a?.Optimized is { } ao ? N(ao.Nodes) : "-",
                K(b.Import), K(b.Optimized), a?.Optimized is { } ak ? K(ak) : "-", a?.Optimized is { } at ? TopOps(at, 6) : "-").Append(" |\n");
        }

        return sb.ToString();
    }

    private static string[] Cells(ModelStats row, int top) =>
    [
        row.Name, row.Importer, N(row.Import!.Nodes), N(row.Optimized!.Nodes), K(row.Import), K(row.Optimized), TopOps(row.Import, top), TopOps(row.Optimized, top),
    ];

    private static string N(int value) => value.ToString(CultureInfo.InvariantCulture);

    private static string K(PhaseStats? phase) => phase?.Kernels is { } k ? N(k) : "n/a";

    private static string TopOps(PhaseStats phase, int top)
        => string.Join(", ", phase.Ops.OrderByDescending(p => p.Value).ThenBy(p => p.Key, StringComparer.Ordinal).Take(top).Select(p => $"{p.Key} {p.Value}"));
}
