namespace Sharplight.Models;

/// <summary>
/// Records what an adapter built a definition from (<see cref="ModelBuildRecord"/>) and turns a record back into sources over a stored
/// definition's weights, for <see cref="ArchitectureCatalog"/>.
/// </summary>
internal static class BuildRecording
{
    /// <summary>The definition with its build record: the sources' metadata and which of its weights and attachments came from which source.</summary>
    public static ModelDefinition Record(ModelDefinition built, ModelSourceSet sources, AdapterOptions options)
    {
        var all = new List<(string Role, ModelSource Source)> { ("", sources.Primary) };
        all.AddRange(sources.Auxiliary.OrderBy(a => a.Key, StringComparer.Ordinal).Select(a => (a.Key, a.Value)));
        string? reason = all.FirstOrDefault(s => s.Source.FormatData is not null) is { Source: { } withData }
            ? $"it was built from {withData.Format}-specific data ({withData.Architecture}), which packages do not store"
            : all.FirstOrDefault(s => !ReferenceEquals(s.Source.Metadata, built.SourceMetadata) && !Storable(s.Source.Metadata)) is { Source: { } odd }
                ? $"the metadata of its {(odd == sources.Primary ? "primary" : "auxiliary")} source ({odd.Architecture}) has values packages cannot store"
                : null;
        var record = options;
        var weightNames = new Dictionary<object, string>(ReferenceEqualityComparer.Instance);
        foreach (var (name, weight) in built.Weights.OrderBy(w => w.Key, StringComparer.Ordinal))
        {
            weightNames.TryAdd(weight, name);
        }

        var attachmentNames = new Dictionary<object, string>(ReferenceEqualityComparer.Instance);
        foreach (var (name, attachment) in built.Attachments.OrderBy(a => a.Key, StringComparer.Ordinal))
        {
            attachmentNames.TryAdd(attachment, name);
        }

        var recorded = new List<ModelBuildSource>();
        if (reason is null)
        {
            foreach (var (role, source) in all)
            {
                var weights = new Dictionary<string, string>(StringComparer.Ordinal);
                var missing = new List<string>();
                foreach (var (name, weight) in source.Weights.OrderBy(w => w.Key, StringComparer.Ordinal))
                {
                    if (weightNames.TryGetValue(weight, out var kept))
                    {
                        weights[name] = kept;
                    }
                    else
                    {
                        missing.Add(name);
                    }
                }

                var attachments = new Dictionary<string, string>(StringComparer.Ordinal);
                foreach (var (name, attachment) in source.Attachments)
                {
                    if (attachmentNames.TryGetValue(attachment, out var kept))
                    {
                        attachments[name] = kept;
                    }
                }

                recorded.Add(new ModelBuildSource
                {
                    Role = role,
                    Format = source.Format,
                    Architecture = source.Architecture,
                    Metadata = ReferenceEquals(source.Metadata, built.SourceMetadata) ? null : source.Metadata,
                    Weights = weights,
                    Attachments = attachments,
                    MissingWeights = missing,
                });
            }
        }

        return Copy(built, built.OwnedResources, new ModelBuildRecord
        {
            EngineVersion = ModelBuildRecord.CurrentEngineVersion,
            BuilderRevision = ModelBuildRecord.CurrentBuilderRevision,
            NotRebuildableReason = reason,
            Sources = recorded,
            KvCacheType = record.KvCacheType,
            ContextLength = record.ContextLength,
            RecurrentStateType = record.RecurrentStateType,
            ConvWindowType = record.ConvWindowType,
            IncludeAuxiliaryGraphs = record.IncludeAuxiliaryGraphs,
            EmbeddingPooling = record.EmbeddingPooling,
            EmbeddingNormalize = record.EmbeddingNormalize,
            Dimensions = record.Dimensions,
        });
    }

    /// <summary>
    /// The sources a stored definition was built from, over its stored weights, attachments and metadata. A definition without a record
    /// (packages written before records existed) gives its primary source alone, with the stored names.
    /// </summary>
    public static ModelSourceSet Sources(ModelDefinition stored)
    {
        var record = stored.BuildRecord;
        if (record is null)
        {
            return new ModelSourceSet
            {
                Primary = new ModelSource
                {
                    Format = ModelFormats.Slm,
                    Architecture = stored.Architecture,
                    Metadata = stored.SourceMetadata,
                    Weights = stored.Weights,
                    Attachments = stored.Attachments,
                },
            };
        }

        ModelSource? primary = null;
        var auxiliary = new Dictionary<string, ModelSource>(StringComparer.Ordinal);
        foreach (var source in record.Sources)
        {
            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            foreach (var (name, kept) in source.Weights)
            {
                if (stored.Weights.TryGetValue(kept, out var weight))
                {
                    weights[name] = weight;
                }
            }

            var attachments = new Dictionary<string, IWeightSource>(StringComparer.Ordinal);
            foreach (var (name, kept) in source.Attachments)
            {
                if (stored.Attachments.TryGetValue(kept, out var attachment))
                {
                    attachments[name] = attachment;
                }
            }

            var opened = new ModelSource
            {
                Format = source.Format,
                Architecture = source.Architecture,
                Metadata = source.Metadata ?? stored.SourceMetadata,
                Weights = weights,
                Attachments = attachments,
            };
            if (source.Role.Length == 0)
            {
                primary = opened;
            }
            else
            {
                auxiliary[source.Role] = opened;
            }
        }

        return new ModelSourceSet
        {
            Primary = primary ?? throw new InvalidDataException("The build record has no primary source."),
            Auxiliary = auxiliary,
        };
    }

    /// <summary>Whether the package metadata codec can write <paramref name="metadata"/>.</summary>
    private static bool Storable(IReadOnlyDictionary<string, object> metadata)
    {
        try
        {
            using var writer = new BinaryWriter(Stream.Null);
            Package.MetadataCodec.Write(writer, metadata);
            return true;
        }
        catch (NotSupportedException)
        {
            return false;
        }
    }

    /// <summary>A copy of <paramref name="definition"/> with other owned resources and build record.</summary>
    public static ModelDefinition Copy(ModelDefinition definition, IReadOnlyList<IDisposable> ownedResources, ModelBuildRecord? buildRecord) => new()
    {
        Architecture = definition.Architecture,
        Name = definition.Name,
        Weights = definition.Weights,
        Graphs = definition.Graphs,
        States = definition.States,
        Properties = definition.Properties,
        SourceMetadata = definition.SourceMetadata,
        Description = definition.Description,
        Attachments = definition.Attachments,
        OwnedResources = ownedResources,
        BuildRecord = buildRecord,
    };
}
