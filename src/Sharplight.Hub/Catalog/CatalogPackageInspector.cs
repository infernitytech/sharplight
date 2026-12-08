using System.Globalization;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;

namespace Sharplight.Hub.Catalog;

/// <summary>
/// Opens a built package with the engine's reader (no weights are loaded) and reads what the manifest of a catalog variant needs
/// (<see cref="CatalogManifestFactory"/>): the model, the weight bytes per type and, for decoders, the measured per-slot state and routed experts.
/// The model feed's tool and Sharplight Server's verified-catalog installs use it, so both describe a package the same way.
/// </summary>
public static class CatalogPackageInspector
{
    /// <summary>The context length the default memory figure is given for (the engine's default load context).</summary>
    public const int DefaultContextTokens = PrecompileOptions.DefaultContextLength;

    /// <summary>Prefill batch the activation estimate assumes (tokens).</summary>
    private const int PrefillTokens = 512;

    private static readonly string[] ContextKeys = ["context_length", "max_position_embeddings", "n_ctx_train", "max_context", "n_text_ctx"];

    /// <summary>Inspects <paramref name="path"/>.</summary>
    /// <param name="path">The <c>.slm</c> file.</param>
    /// <returns>The inspection.</returns>
    /// <exception cref="InvalidDataException">The file is not a readable package.</exception>
    public static CatalogPackageInspection Inspect(string path)
    {
        var info = Sharplight.Package.ModelPackage.Inspect(path);
        var definition = info.Definition;
        var properties = definition.Properties.Concat(definition.Metadata).ToList();
        var parameters = info.ParameterCount;
        var template = properties.Any(property => property.Key.Contains("chat_template", StringComparison.OrdinalIgnoreCase));
        var contextLength = ContextLength(properties);
        var types = info.Weights.GroupBy(weight => weight.Type.Name, StringComparer.OrdinalIgnoreCase)
            .Select(group => KeyValuePair.Create(group.Key.ToLowerInvariant(), group.Sum(weight => weight.ByteSize)))
            .OrderByDescending(pair => pair.Value)
            .ThenBy(pair => pair.Key, StringComparer.Ordinal)
            .ToList();
        var inspection = new CatalogPackageInspection(
            string.IsNullOrWhiteSpace(definition.Name) ? Path.GetFileNameWithoutExtension(path) : definition.Name,
            definition.HasDescription ? definition.Description.Kind : "text-generation",
            string.IsNullOrWhiteSpace(definition.Architecture) ? null : definition.Architecture,
            contextLength,
            parameters,
            info.WeightBytes,
            info.Version,
            template)
        {
            WeightTypes = types,
            HasVisionTower = definition.Graphs.Any(graph => graph.Name == WellKnown.VisionEncodeGraph),
            HasAudioTower = definition.Graphs.Any(graph => graph.Name == Architectures.ChunkedAudioTowerGraph.AudioEncodeGraph),
        };
        return definition.Graphs.Any(graph => graph.Name == WellKnown.DecodeGraph) ? MeasureDecoder(path, contextLength ?? DefaultContextTokens, inspection) : inspection;
    }

    // Opens the full definition (weights stay in the file) to size the decode graph's state and its routed experts.
    private static CatalogPackageInspection MeasureDecoder(string path, int maxTokens, CatalogPackageInspection inspection)
    {
        var source = new ModelPackageImporter().Open(path);
        try
        {
            return source.Definition is { } full && full.Graphs.TryGetValue(WellKnown.DecodeGraph, out var decode)
                ? inspection with { Context = Measure(decode, maxTokens), Experts = MeasureExperts(decode) }
                : inspection;
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>
    /// Measures the per-slot state of <paramref name="decode"/> as the single-sequence session holds it (<see cref="LlmModel.EstimateSessionFootprint"/>:
    /// the caches only sliding-window attention reads are window-sized rings, not a row per position): exactly at the default and the
    /// maximum context, and the growth per token between half the maximum and the maximum (where the rings are in use), so
    /// state + per-token · context is exact at long contexts and an upper bound at short ones. The activation estimate is the session's
    /// for a prompt batch at the default context (one logits row).
    /// </summary>
    /// <param name="decode">The decode graph.</param>
    /// <param name="maxTokens">The model's maximum context.</param>
    /// <returns>The figures, or <see langword="null"/> when the graph has no state.</returns>
    public static PackageContextMemory? Measure(ComputeGraph decode, int maxTokens)
    {
        ArgumentNullException.ThrowIfNull(decode);
        int max = Math.Max(maxTokens, 2);
        int defaultTokens = Math.Min(DefaultContextTokens, max);
        int half = max / 2;
        long atMax = StateBytes(decode, max);
        if (atMax <= 0)
        {
            return null;
        }

        long atHalf = StateBytes(decode, half);
        long perToken = Math.Max(0, (atMax - atHalf) / Math.Max(1, max - half));
        long fixedBytes = Math.Max(0, atMax - (perToken * max));
        long activations = LlmModel.EstimateSessionFootprint(decode, defaultTokens, PrefillTokens).ActivationBytes;
        return new PackageContextMemory(perToken, fixedBytes, defaultTokens, StateBytes(decode, defaultTokens), max, atMax, activations);
    }

    /// <summary>
    /// The routed experts of <paramref name="decode"/>: every expert-indexed product (<c>MatMulId</c>) over a bank with more experts than a row
    /// selects (the engine's rule for experts that can stay on disk; banks every row runs through, such as shared experts, do not count), each
    /// bank once, with the bytes of the experts a token selects from it.
    /// </summary>
    /// <param name="decode">The decode graph.</param>
    /// <returns>The figures, or <see langword="null"/> when the graph has no routed experts.</returns>
    public static PackageExpertMemory? MeasureExperts(ComputeGraph decode)
    {
        ArgumentNullException.ThrowIfNull(decode);
        long bytes = 0;
        long perToken = 0;
        var seen = new HashSet<WeightInfo>();
        foreach (var node in decode.Nodes)
        {
            if (node.Op.Name == "MatMulId" && node.Inputs.Length == 3 && node.Inputs[1].Weight is { } weight && weight.Shape.Rank == 3 && !weight.Shape[0].IsSymbolic
                && node.Inputs[2].Shape is { Rank: 2 } ids && !ids[1].IsSymbolic && weight.Shape[0].Fixed > ids[1].Fixed && seen.Add(weight))
            {
                bytes += weight.ByteSize;
                perToken += weight.ByteSize / weight.Shape[0].Fixed * ids[1].Fixed;
            }
        }

        return bytes > 0 ? new PackageExpertMemory(bytes, perToken) : null;
    }

    // The session's rings hold a prompt batch beyond the window, so the state is sized for the prefill batch the activations assume.
    private static long StateBytes(ComputeGraph decode, int context) =>
        LlmModel.EstimateSessionFootprint(decode, context, PrefillTokens).StateBytes;

    private static int? ContextLength(IEnumerable<KeyValuePair<string, object>> properties)
    {
        foreach (var (key, value) in properties)
        {
            if (ContextKeys.Any(candidate => key.EndsWith(candidate, StringComparison.OrdinalIgnoreCase))
                && long.TryParse(Convert.ToString(value, CultureInfo.InvariantCulture), NumberStyles.Integer, CultureInfo.InvariantCulture, out var length)
                && length is > 0 and <= int.MaxValue)
            {
                return (int)length;
            }
        }

        return null;
    }
}
