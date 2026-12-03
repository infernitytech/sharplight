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
/// artifact sets are dropped unless <see cref="PackageWriteOptions.KeepArtifacts"/> is set. Behind <see cref="PackageTools.Quantize"/>.
/// </summary>
internal static class PackageQuantizer
{
    /// <summary>Re-quantizes <paramref name="path"/> and writes the result.</summary>
    /// <param name="path">The existing package.</param>
    /// <param name="destinationPath">
    /// The package to write (replaced atomically), or <see langword="null"/> (or <paramref name="path"/> itself) to replace the input
    /// package in place; the input is only replaced after the new package was written completely.
    /// </param>
    /// <param name="options">What to convert to.</param>
    /// <param name="progress">Receives messages, or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Cancels before the write and between weights.</param>
    /// <exception cref="FileNotFoundException">The package does not exist.</exception>
    /// <exception cref="InvalidDataException">The file is not a supported package.</exception>
    /// <exception cref="NotSupportedException">The requantizer cannot encode the target type (or an override's type).</exception>
    public static PackageQuantizeResult Quantize(string path, string? destinationPath, PackageQuantizeOptions options, IProgress<PackageProgress>? progress,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var log = PackageProgress.Log(progress);
        CheckEncodable(options.Type, options.Requantizer);
        if (options.Mix is { RequiresImportance: true } && options.Importance is null && !options.DryRun)
        {
            throw new InvalidOperationException($"The {options.Mix.Name} mix needs an importance matrix (llama.cpp refuses it without one).");
        }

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
            foreach (var d in decisions)
            {
                if (d.Converted)
                {
                    CheckEncodable(d.To, options.Requantizer);
                }
            }

            ReportMissingImportance(decisions, options, log);
            CheckRequiredImportance(source, decisions, options, log);
            long before = WeightCodebookCodec.StoredBytes(source.Weights.Values);
            var weights = new Dictionary<string, WeightInfo>(source.Weights.Count, StringComparer.Ordinal);
            foreach (var d in decisions)
            {
                var w = source.Weights[d.Name];
                weights[d.Name] = d.Converted
                    ? new WeightInfo { Name = w.Name, Type = d.To, Shape = w.Shape, Source = new RequantizedWeightSource(w, d.To, options.Requantizer, ImportanceFor(w, d.To, options)), InputOrder = w.InputOrder }
                    : w;
            }

            long after = WeightCodebookCodec.StoredBytes(weights.Values);
            if (options.DryRun)
            {
                return new PackageQuantizeResult(path, decisions, before, after, file.ArtifactSets.Count, 0, stopwatch.Elapsed);
            }

            var definition = Rebind(source, weights);
            var artifacts = ReadArtifacts(path, file.ArtifactSets.Count, options, log);
            var finalPath = inPlace ? path : destinationPath!;
            if (inPlace)
            {
                // Save reads the weights from the open mapping, so it cannot overwrite the input directly: write a sibling
                // temporary package, close the mapping and move it over the input.
                var temporary = path + ".quantized";
                try
                {
                    ModelPackage.Save(temporary, definition, artifacts, progress, cancellationToken);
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
                ModelPackage.Save(destinationPath!, definition, artifacts, progress, cancellationToken);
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
    public static IReadOnlyList<WeightQuantizeDecision> Plan(ModelDefinition definition, PackageQuantizeOptions options)
    {
        var uses = Uses(definition);
        var architecture = QuantizationMixModel.ArchitectureOf(definition, options.SourceArchitecture);
        bool projectionIndexer = QuantizationMixModel.HasProjectionIndexer(definition);
        var model = options.Mix is null ? null : QuantizationMixModel.Read(definition, options.Importance is not null, architecture);
        var result = new List<WeightQuantizeDecision>(definition.Weights.Count);
        foreach (var w in definition.Weights.Values.OrderBy(w => w.Name, StringComparer.Ordinal))
        {
            var (to, reason) = Choose(w, uses.GetValueOrDefault(w.Name), options, model, architecture, projectionIndexer);
            if (to is not null && ImportanceFor(w, to, options) is not null)
            {
                reason += ", imatrix";
            }

            result.Add(new WeightQuantizeDecision(w.Name, w.Type, to ?? w.Type, reason));
        }

        return result;
    }

    /// <summary>The target type of one weight, or <see langword="null"/> to keep it, with the reason.</summary>
    private static (DataType? Type, string Reason) Choose(WeightInfo w, WeightUse use, PackageQuantizeOptions options, QuantizationMixModel? model,
        QuantizationArchitecture architecture, bool projectionIndexer)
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

        DataType target = options.Type;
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

        if (!manual && IsRouter(w.Name))
        {
            // llama.cpp never quantizes MoE routers (ffn_gate_inp), --pure included.
            return (null, "MoE router");
        }

        if (!manual && QuantizationExclusions.Reason(w.Name, architecture, projectionIndexer) is { } kept)
        {
            // tensor_allows_quantization: llama.cpp keeps these at their source type with every target, --pure included.
            return (null, kept);
        }

        if (!manual && options.Mix is { } mix)
        {
            var chosen = QuantizationMixRules.Choose(mix, model!, w.Name, w.Shape[-1].Fixed, options.OutputType, options.TokenEmbeddingType);
            if (chosen is null)
            {
                return (null, $"{mix.Name} rule keeps {w.Type.Name}");
            }

            if (chosen != target)
            {
                rule = $"{mix.Name} rule";
                target = chosen;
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

        long k = w.Shape[-1].Fixed;
        if (k % w.Type.BlockSize != 0)
        {
            return (null, $"rows of {k} do not hold whole {w.Type.Name} blocks");
        }

        if (k % target.BlockSize != 0)
        {
            // As llama.cpp: K-quants fall back to a 32-element format of similar precision for rows that are not whole super-blocks.
            if (Fallback(target) is { } fallback && k % fallback.BlockSize == 0)
            {
                if (!options.Requantizer.CanEncode(fallback))
                {
                    return (null, $"rows of {k} do not hold whole {target.Name} blocks");
                }

                rule += $", {fallback.Name} for rows of {k}";
                target = fallback;
            }
            else if (!manual && w.Type == DataType.F32 && options.Requantizer.CanEncode(DataType.F16))
            {
                // llama.cpp's tensor_type_fallback: rows that fit no block of the target nor of its fallback are written as f16 ("must use
                // F16 due to unusual shape"). Only for f32 sources: llama.cpp writes bf16 sources as f16 too, which can overflow, so bf16
                // stays bf16 (same size); an explicit --override keeps the source as before.
                rule += $", f16 for rows of {k}";
                target = DataType.F16;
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

        return w.Type == target ? (null, "already " + target.Name) : (target, rule);
    }

    /// <summary>llama.cpp's <c>fallback_type_for</c>: the 32-element format for rows that are not whole 256-element super-blocks.</summary>
    private static DataType? Fallback(DataType t)
        => t == DataType.Q4_K ? DataType.Q5_0
            : t == DataType.Q5_K ? DataType.Q5_1
            : t == DataType.Q6_K ? DataType.Q8_0
            : t == DataType.Q2_K || t == DataType.Q3_K ? DataType.Q4_0
            : t == DataType.IQ4_XS || t == DataType.IQ1_S || t == DataType.IQ1_M || t == DataType.IQ2_XXS || t == DataType.IQ2_XS
                || t == DataType.IQ2_S || t == DataType.IQ3_XXS || t == DataType.IQ3_S ? DataType.IQ4_NL
            : null;

    /// <summary>MoE router weights (llama.cpp's <c>ffn_gate_inp</c>), which llama.cpp keeps as they are.</summary>
    private static bool IsRouter(string name) => name.EndsWith(".router.weight", StringComparison.Ordinal);

    /// <summary>
    /// The importance vector(s) of <paramref name="w"/> when converted to <paramref name="to"/>, or <see langword="null"/> (no matrix, no
    /// entry, or the requantizer encodes <paramref name="to"/> without one).
    /// </summary>
    /// <exception cref="InvalidDataException">The entry's length does not fit the weight.</exception>
    private static float[]? ImportanceFor(WeightInfo w, DataType to, PackageQuantizeOptions options)
    {
        if (options.Importance is null || !options.Importance.TryGetValue(w.Name, out var values) || !options.Requantizer.UsesImportance(to))
        {
            return null;
        }

        long k = w.Shape[-1].Fixed;
        long slices = w.Shape.Rank >= 3 ? w.Shape.Elements() / (k * w.Shape[-2].Fixed) : 1;
        if (values.LongLength != k * slices)
        {
            throw new InvalidDataException($"The importance matrix holds {values.LongLength} values for {w.Name}, which needs {k * slices} ({slices} x {k}).");
        }

        return values;
    }

    private static void ReportMissingImportance(IReadOnlyList<WeightQuantizeDecision> decisions, PackageQuantizeOptions options, Action<string>? log)
    {
        if (options.Importance is null || log is null)
        {
            return;
        }

        var missing = decisions.Where(d => d.Converted && !options.Importance.ContainsKey(d.Name)).Select(d => d.Name).ToList();
        if (missing.Count > 0)
        {
            log($"{missing.Count} converted weight(s) have no importance matrix data: {string.Join(", ", missing.Take(8))}{(missing.Count > 8 ? ", ..." : "")}");
        }

        var names = decisions.Select(d => d.Name).ToHashSet(StringComparer.Ordinal);
        var unknown = options.Importance.Keys.Where(n => !names.Contains(n)).ToList();
        if (unknown.Count > 0)
        {
            log($"{unknown.Count} importance matrix entr{(unknown.Count == 1 ? "y matches" : "ies match")} no weight: {string.Join(", ", unknown.Take(8))}{(unknown.Count > 8 ? ", ..." : "")}");
        }
    }

    /// <summary>
    /// llama.cpp's <c>tensor_requires_imatrix</c> check ("Missing importance matrix for tensor ... in a very low-bit quantization"): a
    /// converted weight whose type needs importance data (iq1 / iq2 / iq3_xxs, q2_k in a <c>Q2_K_S</c> mix; never the embedding table or
    /// the output head), or whose encoder cannot run without it, must have an entry. A dry run only logs the weights.
    /// </summary>
    /// <exception cref="InvalidOperationException">A weight that needs importance data has none.</exception>
    private static void CheckRequiredImportance(ModelDefinition definition, IReadOnlyList<WeightQuantizeDecision> decisions, PackageQuantizeOptions options, Action<string>? log)
    {
        var missing = new List<WeightQuantizeDecision>();
        foreach (var d in decisions)
        {
            if (!d.Converted || ImportanceFor(definition.Weights[d.Name], d.To, options) is not null)
            {
                continue;
            }

            bool llama = options.Mix is { } mix
                ? mix.WeightRequiresImportance(d.To, QuantizationMixModel.CategoryOf(d.Name))
                : QuantizationMixModel.CategoryOf(d.Name) is not (WeightCategory.TokenEmbedding or WeightCategory.Output)
                    && (d.To == DataType.IQ3_XXS || d.To == DataType.IQ2_XXS || d.To == DataType.IQ2_XS || d.To == DataType.IQ2_S
                        || d.To == DataType.IQ1_M || d.To == DataType.IQ1_S);
            if (llama || options.Requantizer.RequiresImportance(d.To))
            {
                missing.Add(d);
            }
        }

        if (missing.Count == 0)
        {
            return;
        }

        string list = string.Join(", ", missing.Take(8).Select(d => $"{d.Name} ({d.To.Name})")) + (missing.Count > 8 ? ", ..." : "");
        if (options.DryRun)
        {
            log?.Invoke($"{missing.Count} weight(s) need importance matrix data: {list}");
            return;
        }

        throw new InvalidOperationException(
            $"{missing.Count} weight(s) need importance matrix data for their very low-bit type (as llama.cpp's tensor_requires_imatrix), "
            + $"but {(options.Importance is null ? "no importance matrix was given" : "the importance matrix has no entry for them")}: {list}");
    }

    internal static double BitsPerElement(DataType t) => t.BlockBytes * 8.0 / t.BlockSize;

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
        return DefinitionCodec.Read(r, weights, [], DefinitionCodec.SectionName, definition.Description, definition.Attachments, definition.BuildRecord);
    }

    /// <summary>The package's artifact sets, read into memory so they survive closing the mapping, when kept.</summary>
    private static IReadOnlyList<ArtifactSet> ReadArtifacts(string path, int stored, PackageQuantizeOptions options, Action<string>? log)
    {
        if (stored == 0)
        {
            return [];
        }

        if (!options.KeepArtifacts)
        {
            log?.Invoke($"Dropping the {stored} artifact set(s) of the package (the re-typed graphs need other kernels; precompile the result).");
            return [];
        }

        return ModelPackage.ReadArtifactSets(path);
    }
}
