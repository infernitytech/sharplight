using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>Writes the human-readable report of <c>info</c>.</summary>
internal sealed class PackageReport(PackageInfo info, IReadOnlyList<SectionEntry> sections, TextWriter output)
{
    private const int HistogramOps = 12;
    private const int MetadataItems = 6;

    public void Write(bool listWeights, bool listEntries)
    {
        output.WriteLine($"{info.Path}: Sharplight package version {info.Version}, {ByteSize.Format(info.FileSize)}"
            + (info.ReclaimableBytes > 0 ? $" ({ByteSize.Format(info.ReclaimableBytes)} reclaimable by compact)" : ""));
        WriteSections();
        WriteDefinition();
        WriteWeights(listWeights);
        WriteArtifactSets(listEntries);
    }

    /// <exception cref="SampleException">The package has no graph named <paramref name="graphName"/>.</exception>
    public void WriteNodes(string graphName)
    {
        var graph = info.Definition.Graphs.FirstOrDefault(g => g.Name == graphName)
            ?? throw new SampleException($"The package has no graph '{graphName}'; graphs: {string.Join(", ", info.Definition.Graphs.Select(g => g.Name))}.");
        output.WriteLine();
        output.WriteLine($"Nodes of {graph.Name}:");
        foreach (var node in graph.Nodes)
        {
            var outputs = string.Join(", ", node.Outputs.Select(o => $"{o.Type}{o.Shape}"));
            output.WriteLine($"  #{node.Id,-5} {node.Op,-22} {outputs,-40} {node.Group,-10} {node.Attributes}");
        }
    }

    private void WriteSections()
    {
        output.WriteLine();
        output.WriteLine("Sections:");
        foreach (var s in sections)
        {
            output.WriteLine($"  {s.Kind}  offset {s.Offset,14:N0}  {ByteSize.Format(s.Length),10}  {s.Name}");
        }
    }

    private void WriteDefinition()
    {
        var definition = info.Definition;
        output.WriteLine();
        output.WriteLine($"Model: {definition.Name} ({definition.Architecture}), {definition.States.Count} state(s)");
        string stored = definition.HasDescription ? "" : " (no description stored)";
        output.WriteLine($"Kind: {definition.Description.Kind}{stored}");
        foreach (var component in definition.Description.Components)
        {
            var parts = new List<string>();
            if (component.Graphs.Count > 0)
            {
                parts.Add($"graphs {string.Join(", ", component.Graphs)}");
            }

            if (component.Attachments.Count > 0)
            {
                parts.Add($"attachments {string.Join(", ", component.Attachments.Keys)}");
            }

            output.WriteLine($"  component {component.Role}{(parts.Count > 0 ? ": " + string.Join("; ", parts) : "")}");
        }

        WriteBuildRecord(definition.BuildRecord);

        foreach (var graph in definition.Graphs)
        {
            output.WriteLine($"  graph {graph.Name}: {graph.NodeCount} nodes, {graph.WeightCount} weights ({ByteSize.Format(graph.WeightBytes)}), {graph.StateCount} states");
            foreach (var input in graph.Inputs)
            {
                output.WriteLine($"    input  {input}");
            }

            foreach (var result in graph.Outputs)
            {
                output.WriteLine($"    output {result}");
            }

            var ops = graph.OpHistogram.Take(HistogramOps).Select(kv => $"{kv.Key} {kv.Value}");
            var more = graph.OpHistogram.Count > HistogramOps ? $", ... ({graph.OpHistogram.Count} ops)" : "";
            output.WriteLine($"    ops    {string.Join(", ", ops)}{more}");
        }

        WriteValues("Properties", definition.Properties);
        WriteValues("Metadata", definition.Metadata);
    }

    private void WriteBuildRecord(Models.ModelBuildRecord? record)
    {
        if (record is null)
        {
            output.WriteLine("Build: no build record (written before Sharplight stored one; rebuild tries the primary source alone)");
            return;
        }

        string engine = record.EngineVersion.Length > 0 ? record.EngineVersion : "unknown engine";
        output.WriteLine($"Build: {engine}, builder revision {record.BuilderRevision} (current {Models.ModelBuildRecord.CurrentBuilderRevision}), "
            + $"KV cache {record.KvCacheType}, context {(record.ContextLength > 0 ? record.ContextLength.ToString(System.Globalization.CultureInfo.InvariantCulture) : "the model's own")}, "
            + (record.IsRebuildable ? "rebuildable" : $"not rebuildable: {record.NotRebuildableReason ?? "no sources"}"));
        foreach (var source in record.Sources)
        {
            string role = source.Role.Length > 0 ? source.Role : "primary";
            string missing = source.MissingWeights.Count > 0 ? $", {source.MissingWeights.Count} source weight(s) not kept" : "";
            output.WriteLine($"  source {role}: {source.Format} {source.Architecture}, {source.Weights.Count} weights{missing}");
        }
    }

    private void WriteValues(string title, IReadOnlyDictionary<string, object> values)
    {
        output.WriteLine($"  {title}:");
        foreach (var key in values.Keys.Order(StringComparer.Ordinal))
        {
            output.WriteLine($"    {key} = {DefinitionInfo.FormatValue(values[key], MetadataItems)}");
        }
    }

    private void WriteWeights(bool list)
    {
        output.WriteLine();
        output.WriteLine($"Weights: {info.Weights.Count}, {ByteSize.Format(info.WeightBytes)}");
        var byType = info.Weights.GroupBy(w => w.Type.Name).OrderByDescending(g => g.Sum(w => w.ByteSize));
        output.WriteLine("  " + string.Join(", ", byType.Select(g => $"{g.Key}: {g.Count()} ({ByteSize.Format(g.Sum(w => w.ByteSize))})")));
        if (info.CodebookWeights.Count > 0)
        {
            output.WriteLine($"  {info.CodebookWeights.Count} weights stored only as their codebook form (dense weights decoded on demand)");
        }

        if (!list)
        {
            return;
        }

        foreach (var w in info.Weights)
        {
            output.WriteLine($"  {w.Name,-48} {w.Type.Name,-6} {w.Shape,-24} {ByteSize.Format(w.ByteSize),10}");
        }
    }

    private string Size(string artifactSetId)
        => sections.FirstOrDefault(s => s.Kind == "ARTS" && s.Name == artifactSetId) is { } section ? $" ({ByteSize.Format(section.Length)})" : "";

    private void WriteArtifactSets(bool listEntries)
    {
        output.WriteLine();
        foreach (var set in info.UnreadableArtifactSets)
        {
            output.WriteLine($"Artifact set {set.Id} cannot be read by this version and is skipped at load{Size(set.Id)}: {set.Reason}");
        }

        if (info.ArtifactSets.Count == 0)
        {
            output.WriteLine("Artifact sets: none (kernels are compiled at load)");
            return;
        }

        output.WriteLine($"Artifact sets: {info.ArtifactSets.Count}");
        foreach (var group in info.ArtifactSets.GroupBy(s => (s.Provider, s.Tier)))
        {
            foreach (var set in group)
            {
                output.WriteLine($"  {set.Provider}/{set.Tier}: {set.EntryCount} entries, {ByteSize.Format(set.TotalBytes)}");
                output.WriteLine($"    {ArtifactDescriptor.Format(set.Descriptor)}");
                if (listEntries)
                {
                    foreach (var entry in set.Entries)
                    {
                        output.WriteLine($"    {entry.Key,-60} {ByteSize.Format(entry.Size),10}");
                    }
                }
            }
        }
    }
}
