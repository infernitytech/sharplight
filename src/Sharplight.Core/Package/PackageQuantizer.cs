using System.Diagnostics;
using System.Text;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>
/// Re-quantizes the matrix weights of an existing package (e.g. F16 / BF16 / Q8_0 → Q4_K) without going back to the model's source,
/// in place or into a new package. Only weights that every graph reads as the weight operand of a product (<c>MatMul</c>,
/// <c>MatMulId</c>) or as an embedding table (<c>Gather</c>) change type, since those ops take any float or quantized format; norms,
/// biases, convolution kernels and everything else keep theirs. Each converted weight is decoded to f32 and encoded into the target
/// format row by row while the package is written (<see cref="IWeightRequantizer"/>); the stored graphs are rebuilt against the new
/// weight types (and type-checked again). Weight layout facts that described the old format (<see cref="WeightInfo.ScaleRowBlock"/>,
/// <see cref="WeightInfo.Activations"/>) are reset for converted weights. States, metadata, the description and attachments are kept;
/// artifact sets are dropped unless <see cref="PackageQuantizeOptions.KeepArtifacts"/> is set.
/// </summary>
public static class PackageQuantizer
{
    /// <summary>Re-quantizes <paramref name="path"/> and writes the result.</summary>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">
    /// The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/> itself) to replace the input
    /// package in place; the input is only replaced after the new package was written completely.
    /// </param>
    /// <param name="options">What to convert to.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The requantizer cannot encode the target type (or an override's type).</exception>
    public static PackageQuantizeResult Quantize(string path, string? destinationPath, PackageQuantizeOptions options)
    {
        CheckEncodable(options.Mix?.DefaultType ?? options.Type, options.Requantizer);
        foreach (var (_, type) in options.Overrides)
        {
            if (type is { } t)
            {
                CheckEncodable(t, options.Requantizer);
            }
        }

        var stopwatch = Stopwatch.StartNew();
        bool inPlace = destinationPath is null || Path.GetFullPath(destinationPath) == Path.GetFullPath(path);
        var file = new PackageFile(path);
        try
        {
            var source = file.Definition;
            var decisions = Plan(source, options);
            long before = source.Weights.Values.Sum(w => w.ByteSize);
            var weights = new Dictionary<string, WeightInfo>(source.Weights.Count, StringComparer.Ordinal);
            foreach (var d in decisions)
            {
                var w = source.Weights[d.Name];
                weights[d.Name] = d.Converted
                    ? new WeightInfo { Name = w.Name, Type = d.To, Shape = w.Shape, Source = new RequantizedWeightSource(w, d.To, options.Requantizer, options.Importance?.GetValueOrDefault(d.Name)), InputOrder = w.InputOrder }
                    : w;
            }

            long after = weights.Values.Sum(w => w.ByteSize);
            if (options.DryRun)
            {
                return new PackageQuantizeResult(path, decisions, before, after, file.ArtifactSets.Count, 0, stopwatch.Elapsed);
            }

            var definition = Rebind(source, weights);
            var artifacts = ReadArtifacts(path, file.ArtifactSets.Count, options);
            var finalPath = inPlace ? path : destinationPath!;
            if (inPlace)
            {
                // Save reads the weights from the open mapping, so it cannot overwrite the input directly: write a sibling
                // temporary package, close the mapping and move it over the input.
                var temporary = path + ".quantized";
                try
                {
                    ModelPackage.Save(temporary, definition, artifacts, options.Log);
                    file.Dispose();
                    File.Move(temporary, path, overwrite: true);
                }
                catch
                {
                    File.Delete(temporary);
                    throw;
                }
            }
            else
            {
                ModelPackage.Save(destinationPath!, definition, artifacts, options.Log);
            }

            return new PackageQuantizeResult(finalPath, decisions, before, after, artifacts.Count, new FileInfo(finalPath).Length, stopwatch.Elapsed);
        }
        finally
        {
            file.Dispose();
        }
    }

    /// <summary>
    /// The type each weight of <paramref name="definition"/> gets for <paramref name="options"/> (no data is read), in name order.
    /// </summary>
    /// <param name="definition">The model.</param>
    /// <param name="options">What to convert to.</param>
    /// <exception cref="InvalidOperationException">The mix needs an importance matrix for a weight that has none.</exception>
    public static IReadOnlyList<WeightQuantizeDecision> Plan(ModelDefinition definition, PackageQuantizeOptions options)
    {
        var uses = Uses(definition);
        var mix = options.Mix is { } m ? (m, MixState(definition, options)) : default((QuantizationMix, QuantizationMixState)?);
        var result = new List<WeightQuantizeDecision>(definition.Weights.Count);

        // llama.cpp's mix counters advance in tensor order: layer by layer, so walk the weights that way.
        foreach (var w in definition.Weights.Values.OrderBy(w => WeightCategories.LayerOf(w.Name)).ThenBy(w => w.Name, StringComparer.Ordinal))
        {
            var (to, reason) = Choose(w, uses.GetValueOrDefault(w.Name), options, mix);
            result.Add(new WeightQuantizeDecision(w.Name, w.Type, to ?? w.Type, reason));
        }

        result.Sort((a, b) => StringComparer.Ordinal.Compare(a.Name, b.Name));
        return result;
    }

    /// <summary>The model facts a mix reads, from the definition's metadata and weights.</summary>
    private static QuantizationMixState MixState(ModelDefinition definition, PackageQuantizeOptions options)
    {
        int heads = MetadataInt(definition, ".attention.head_count");
        int kvHeads = MetadataInt(definition, ".attention.kv_head_count");
        if (kvHeads == 0)
        {
            kvHeads = heads;
        }

        int experts = MetadataInt(definition, ".moe.expert_count");
        if (experts == 0)
        {
            // Without the hyper-parameter: the leading dimension of stacked expert weights.
            experts = definition.Weights.Values.Where(w => w.Shape.Rank == 3 && w.Name.Contains(".experts.", StringComparison.Ordinal) && !w.Shape[0].IsSymbolic)
                .Select(w => (int)w.Shape[0].Fixed).DefaultIfEmpty(0).Max();
        }
        int maxLayer = definition.Weights.Keys.Select(WeightCategories.LayerOf).DefaultIfEmpty(-1).Max();
        int layers = definition.Property("n_layer", 0);
        if (layers == 0)
        {
            layers = MetadataInt(definition, ".layer_count");
        }

        return new QuantizationMixState
        {
            HeadsPerKvHead = kvHeads > 0 ? heads / kvHeads : 0,
            ExpertCount = experts,
            LayerCount = Math.Max(layers, maxLayer + 1),
            AttentionVCount = definition.Weights.Keys.Count(n => WeightCategories.Of(n) is WeightCategory.AttentionV or WeightCategory.AttentionQkv),
            HasImportance = options.Importance is not null,
            TiedEmbeddings = !definition.Weights.Keys.Any(n => WeightCategories.Of(n) == WeightCategory.Output),
        };
    }

    /// <summary>An integer hyper-parameter by key suffix (the model's own architecture prefix first), or 0.</summary>
    private static int MetadataInt(ModelDefinition definition, string suffix)
    {
        var md = definition.SourceMetadata;
        object? value = md.TryGetValue(definition.Architecture + suffix, out var own) ? own
            : md.Where(kv => kv.Key.EndsWith(suffix, StringComparison.Ordinal) && kv.Key.IndexOf('.') == kv.Key.Length - suffix.Length)
                .Select(kv => kv.Value).FirstOrDefault();
        if (value is System.Collections.IEnumerable list and not string)
        {
            value = list.Cast<object>().FirstOrDefault();
        }

        return value is IConvertible c ? c.ToInt32(System.Globalization.CultureInfo.InvariantCulture) : 0;
    }

    /// <summary>The target type of one weight, or <see langword="null"/> to keep it, with the reason.</summary>
    private static (DataType? Type, string Reason) Choose(WeightInfo w, WeightUse use, PackageQuantizeOptions options, (QuantizationMix Mix, QuantizationMixState State)? mix)
    {
        if (use == WeightUse.None)
        {
            return (null, "not read by a graph");
        }

        if ((use & WeightUse.Other) != 0)
        {
            return (null, "not only a product weight or embedding table");
        }

        if ((use & WeightUse.Product) == 0 && !options.IncludeEmbeddings)
        {
            return (null, "embedding table");
        }

        DataType target = mix is { } mx ? mx.Mix.DefaultType : options.Type;
        string rule = (use & WeightUse.Product) != 0 ? "product weight" : "embedding table";
        bool manual = false;
        foreach (var (pattern, type) in options.Overrides)
        {
            if (pattern.IsMatch(w.Name))
            {
                if (type is null)
                {
                    return (null, $"kept by /{pattern}/");
                }

                target = type;
                rule = $"/{pattern}/";
                manual = true;
                break;
            }
        }

        if (w.Shape.Rank < 2 || w.Shape.Dims.Any(d => d.IsSymbolic))
        {
            return (null, "not a matrix");
        }

        long k = w.Shape[-1].Fixed;
        if (mix is { } chosen && !manual)
        {
            if (WeightCategories.NeverQuantized(w.Name))
            {
                return (null, "not quantized by llama.cpp mixes");
            }

            var category = WeightCategories.Of(w.Name);
            var mixed = chosen.Mix.Choose(category, w.Name, k, chosen.State);
            rule = mixed == chosen.Mix.DefaultType ? $"{chosen.Mix.Name}" : $"{chosen.Mix.Name} {Describe(category)}";
            target = mixed;
            if (chosen.Mix.RequiresImportance && target == chosen.Mix.DefaultType && category is not (WeightCategory.Output or WeightCategory.TokenEmbedding)
                && options.Importance?.ContainsKey(w.Name) != true)
            {
                throw new InvalidOperationException($"The {chosen.Mix.Name} mix needs an importance matrix for {w.Name} ({target.Name}).");
            }
        }

        if (w.Type == target)
        {
            return (null, "already " + target.Name);
        }

        if (!options.Requantizer.CanDecode(w.Type))
        {
            return (null, $"{w.Type.Name} cannot be decoded");
        }

        if (k % w.Type.BlockSize != 0)
        {
            return (null, $"rows of {k} do not hold whole {w.Type.Name} blocks");
        }

        if (k % target.BlockSize != 0)
        {
            // As llama.cpp: 256-element formats fall back to a 32-element format of similar precision for rows that are not whole
            // super-blocks.
            if (Fallback(target) is { } fallback && k % fallback.BlockSize == 0 && options.Requantizer.CanEncode(fallback))
            {
                rule += $", {fallback.Name} for rows of {k}";
                target = fallback;
            }
            else
            {
                return (null, $"rows of {k} do not hold whole {target.Name} blocks");
            }
        }

        if (!options.AllowUpcast && BitsPerElement(w.Type) <= BitsPerElement(target))
        {
            return (null, $"{w.Type.Name} is not wider than {target.Name}");
        }

        if (options.Importance?.ContainsKey(w.Name) == true)
        {
            rule += ", imatrix";
        }

        return w.Type == target ? (null, "already " + target.Name) : (target, rule);
    }

    private static string Describe(WeightCategory category) => category switch
    {
        WeightCategory.Output => "head",
        WeightCategory.TokenEmbedding => "tied head",
        WeightCategory.AttentionV or WeightCategory.AttentionQkv => "value",
        WeightCategory.AttentionK => "key",
        WeightCategory.AttentionOutput => "attention output",
        WeightCategory.FfnDown => "down",
        _ => "rule",
    };

    /// <summary>llama.cpp's fallback_type_for: the 32-element format a 256-element format falls back to.</summary>
    private static DataType? Fallback(DataType t)
        => t == DataType.Q4_K ? DataType.Q5_0 : t == DataType.Q5_K ? DataType.Q5_1 : t == DataType.Q6_K ? DataType.Q8_0
            : t == DataType.Q2_K || t == DataType.Q3_K ? DataType.Q4_0 : t == DataType.IQ4_XS ? DataType.IQ4_NL : null;

    private static double BitsPerElement(DataType t) => t.BlockBytes * 8.0 / t.BlockSize;

    private static void CheckEncodable(DataType type, IWeightRequantizer requantizer)
    {
        if (!requantizer.CanEncode(type))
        {
            throw new NotSupportedException($"Cannot quantize weights to {type.Name}.");
        }
    }

    /// <summary>How the graphs read each weight (all graphs, subgraphs included).</summary>
    private static Dictionary<string, WeightUse> Uses(ModelDefinition definition)
    {
        var uses = new Dictionary<string, WeightUse>(StringComparer.Ordinal);
        foreach (var g in definition.Graphs.Values.SelectMany(DefinitionCodec.WithSubgraphs))
        {
            foreach (var n in g.Nodes)
            {
                for (int i = 0; i < n.Inputs.Length; i++)
                {
                    var v = n.Inputs[i];
                    if (v.Kind != ValueKind.Weight)
                    {
                        continue;
                    }

                    var use = (n.Op.Name, i) switch
                    {
                        ("MatMul", 1) or ("MatMulId", 1) => WeightUse.Product,
                        ("Gather", 0) => WeightUse.Table,
                        _ => WeightUse.Other,
                    };
                    uses[v.Weight!.Name] = uses.GetValueOrDefault(v.Weight.Name) | use;
                }
            }
        }

        return uses;
    }

    /// <summary>The definition with its graphs rebuilt against <paramref name="weights"/> (types inferred and checked again).</summary>
    private static ModelDefinition Rebind(ModelDefinition definition, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        var stream = new MemoryStream();
        using (var w = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true))
        {
            DefinitionCodec.Write(w, definition);
        }

        stream.Position = 0;
        using var r = new BinaryReader(stream, Encoding.UTF8);
        return DefinitionCodec.Read(r, weights, [], DefinitionCodec.SectionName, definition.Description, definition.Attachments);
    }

    /// <summary>The package's artifact sets, read into memory so they survive closing the mapping, when kept.</summary>
    private static IReadOnlyList<CompilationCache> ReadArtifacts(string path, int stored, PackageQuantizeOptions options)
    {
        if (stored == 0)
        {
            return [];
        }

        if (!options.KeepArtifacts)
        {
            options.Log?.Invoke($"Dropping the {stored} artifact set(s) of the package (the re-typed graphs need other kernels; precompile the result).");
            return [];
        }

        return ModelPackage.ReadArtifactSets(path);
    }
}
