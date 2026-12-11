using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// The BILD section (<see cref="ModelBuildRecord"/>): <c>i32 layout</c> (1), engine version, builder revision, not-rebuildable reason,
/// the adapter options (KV cache type, context length, recurrent state type, auxiliary graphs, embedding pooling / normalization,
/// dimensions) and per source its role, format, architecture, metadata (or none = the definition's), weight and attachment name maps
/// and missing weight names. Layout 2 (#2415) appends the convolution window type (<see cref="ModelBuildRecord.ConvWindowType"/>); it is
/// written only for definitions that have one, so every other record stays layout 1 and readable by older engines. Readers of a newer
/// layout ignore the section (the package then loads with its stored graphs only).
/// </summary>
internal static class BuildRecordCodec
{
    /// <summary>The layout <see cref="Write"/> writes for records without a <see cref="ModelBuildRecord.ConvWindowType"/>.</summary>
    public const int Layout = 1;

    /// <summary>The layout <see cref="Write"/> writes for records with a <see cref="ModelBuildRecord.ConvWindowType"/>: layout 1 and that type.</summary>
    public const int WindowLayout = 2;

    public static void Write(BinaryWriter w, ModelBuildRecord record)
    {
        w.Write(record.ConvWindowType is null ? Layout : WindowLayout);
        MetadataCodec.WriteString(w, record.EngineVersion);
        w.Write(record.BuilderRevision);
        WriteOptional(w, record.NotRebuildableReason);
        MetadataCodec.WriteString(w, record.KvCacheType.Name);
        w.Write(record.ContextLength);
        MetadataCodec.WriteString(w, record.RecurrentStateType.Name);
        w.Write(record.IncludeAuxiliaryGraphs);
        WriteOptional(w, record.EmbeddingPooling);
        w.Write((byte)(record.EmbeddingNormalize is null ? 0 : record.EmbeddingNormalize.Value ? 2 : 1));
        var dimensions = record.Dimensions.OrderBy(d => d.Key, StringComparer.Ordinal).ToList();
        w.Write(dimensions.Count);
        foreach (var (name, value) in dimensions)
        {
            MetadataCodec.WriteString(w, name);
            w.Write(value);
        }

        w.Write(record.Sources.Count);
        foreach (var source in record.Sources)
        {
            MetadataCodec.WriteString(w, source.Role);
            MetadataCodec.WriteString(w, source.Format);
            MetadataCodec.WriteString(w, source.Architecture);
            w.Write(source.Metadata is not null);
            if (source.Metadata is not null)
            {
                MetadataCodec.Write(w, source.Metadata);
            }

            WriteNames(w, source.Weights);
            WriteNames(w, source.Attachments);
            w.Write(source.MissingWeights.Count);
            foreach (var name in source.MissingWeights)
            {
                MetadataCodec.WriteString(w, name);
            }
        }

        if (record.ConvWindowType is { } window)
        {
            MetadataCodec.WriteString(w, window.Name);
        }
    }

    /// <summary>Reads a record, or returns <see langword="null"/> for a layout this version does not know.</summary>
    public static ModelBuildRecord? Read(BinaryReader r)
    {
        int layout = r.ReadInt32();
        if (layout is not (Layout or WindowLayout))
        {
            return null;
        }

        string engineVersion = MetadataCodec.ReadString(r);
        int revision = r.ReadInt32();
        string? reason = ReadOptional(r);
        var kvCacheType = DataType.Get(MetadataCodec.ReadString(r));
        int contextLength = r.ReadInt32();
        var recurrentStateType = DataType.Get(MetadataCodec.ReadString(r));
        bool auxiliaryGraphs = r.ReadBoolean();
        string? pooling = ReadOptional(r);
        byte normalize = r.ReadByte();
        int dimensionCount = r.ReadInt32();
        var dimensions = new Dictionary<string, long>(StringComparer.Ordinal);
        for (int i = 0; i < dimensionCount; i++)
        {
            string name = MetadataCodec.ReadString(r);
            dimensions[name] = r.ReadInt64();
        }

        int sourceCount = r.ReadInt32();
        var sources = new List<ModelBuildSource>(sourceCount);
        for (int i = 0; i < sourceCount; i++)
        {
            string role = MetadataCodec.ReadString(r);
            string format = MetadataCodec.ReadString(r);
            string architecture = MetadataCodec.ReadString(r);
            var metadata = r.ReadBoolean() ? MetadataCodec.Read(r) : null;
            var weights = ReadNames(r);
            var attachments = ReadNames(r);
            int missingCount = r.ReadInt32();
            var missing = new List<string>(missingCount);
            for (int j = 0; j < missingCount; j++)
            {
                missing.Add(MetadataCodec.ReadString(r));
            }

            sources.Add(new ModelBuildSource
            {
                Role = role,
                Format = ModelFormats.Normalize(format),
                Architecture = architecture,
                Metadata = metadata,
                Weights = weights,
                Attachments = attachments,
                MissingWeights = missing,
            });
        }

        var convWindowType = layout == WindowLayout ? DataType.Get(MetadataCodec.ReadString(r)) : null;
        return new ModelBuildRecord
        {
            EngineVersion = engineVersion,
            BuilderRevision = revision,
            NotRebuildableReason = reason,
            KvCacheType = kvCacheType,
            ContextLength = contextLength,
            RecurrentStateType = recurrentStateType,
            ConvWindowType = convWindowType,
            IncludeAuxiliaryGraphs = auxiliaryGraphs,
            EmbeddingPooling = pooling,
            EmbeddingNormalize = normalize == 0 ? null : normalize == 2,
            Dimensions = dimensions,
            Sources = sources,
        };
    }

    /// <summary>Name maps store an empty target for names the definition keeps unchanged.</summary>
    private static void WriteNames(BinaryWriter w, IReadOnlyDictionary<string, string> names)
    {
        var ordered = names.OrderBy(n => n.Key, StringComparer.Ordinal).ToList();
        w.Write(ordered.Count);
        foreach (var (from, to) in ordered)
        {
            MetadataCodec.WriteString(w, from);
            MetadataCodec.WriteString(w, from == to ? "" : to);
        }
    }

    private static Dictionary<string, string> ReadNames(BinaryReader r)
    {
        int count = r.ReadInt32();
        var names = new Dictionary<string, string>(count, StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            string from = MetadataCodec.ReadString(r);
            string to = MetadataCodec.ReadString(r);
            names[from] = to.Length == 0 ? from : to;
        }

        return names;
    }

    private static void WriteOptional(BinaryWriter w, string? value)
    {
        w.Write(value is not null);
        if (value is not null)
        {
            MetadataCodec.WriteString(w, value);
        }
    }

    private static string? ReadOptional(BinaryReader r) => r.ReadBoolean() ? MetadataCodec.ReadString(r) : null;
}
