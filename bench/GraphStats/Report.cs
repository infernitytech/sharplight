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

    /// <summary>
    /// Two runs side by side: nodes, kernels and (with <c>--time</c>) CPU milliseconds of the optimized graph, before and after, and the ops
    /// whose counts changed.
    /// </summary>
    public static string Merge(IReadOnlyList<ModelStats> before, IReadOnlyList<ModelStats> after)
    {
        var sb = new StringBuilder();
        sb.Append("| model | importer | nodes import | nodes opt before | nodes opt after | kernels opt before | kernels opt after | CPU ms before | CPU ms after | ops that changed (opt before → after) |\n");
        sb.Append("|---|---|--:|--:|--:|--:|--:|--:|--:|---|\n");
        var afterByName = after.ToDictionary(r => r.Name);
        foreach (var b in before.Where(r => r.Import is not null))
        {
            afterByName.TryGetValue(b.Name, out var a);
            var ao = a?.Optimized;
            sb.Append("| ").AppendJoin(" | ", b.Name, b.Importer, N(b.Import!.Nodes), N(b.Optimized!.Nodes), ao is null ? "-" : N(ao.Nodes),
                K(b.Optimized), ao is null ? "-" : K(ao), Ms(b.Optimized), Ms(ao), ao is null ? "-" : ChangedOps(b.Optimized, ao)).Append(" |\n");
        }

        return sb.ToString();
    }

    /// <summary>The ops whose node counts differ between two phases, largest change first.</summary>
    private static string ChangedOps(PhaseStats before, PhaseStats after)
    {
        var changes = before.Ops.Keys.Union(after.Ops.Keys)
            .Select(op => (Op: op, Before: before.Ops.GetValueOrDefault(op), After: after.Ops.GetValueOrDefault(op)))
            .Where(c => c.Before != c.After)
            .OrderByDescending(c => Math.Abs(c.Before - c.After)).ThenBy(c => c.Op, StringComparer.Ordinal)
            .Select(c => $"{c.Op} {c.Before} → {c.After}")
            .ToList();
        return changes.Count == 0 ? "—" : string.Join(", ", changes);
    }

    private static string Ms(PhaseStats? phase) => phase?.CpuMs is { } ms ? ms.ToString("F1", CultureInfo.InvariantCulture) : "-";

    private static string[] Cells(ModelStats row, int top) =>
    [
        row.Name, row.Importer, N(row.Import!.Nodes), N(row.Optimized!.Nodes), K(row.Import), K(row.Optimized), TopOps(row.Import, top), TopOps(row.Optimized, top),
    ];

    private static string N(int value) => value.ToString(CultureInfo.InvariantCulture);

    private static string K(PhaseStats? phase) => phase?.Kernels is { } k ? N(k) : "n/a";

    private static string TopOps(PhaseStats phase, int top)
        => string.Join(", ", phase.Ops.OrderByDescending(p => p.Value).ThenBy(p => p.Key, StringComparer.Ordinal).Take(top).Select(p => $"{p.Key} {p.Value}"));
}
