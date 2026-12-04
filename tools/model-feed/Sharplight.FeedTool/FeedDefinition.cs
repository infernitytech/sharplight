using System.Text.RegularExpressions;
using Sharplight.Hub.Catalog;
using Sharplight.Package;

namespace Sharplight.FeedTool;

/// <summary>
/// What the official feed publishes (<c>tools/model-feed/feed-models.json</c>, docs/model-feed.md "Feed models"): logical model ids,
/// each with its variants built from verified-catalog variants, optionally quantized by Sharplight. Package ids are
/// <c>&lt;model&gt;.&lt;variant&gt;</c> (<c>gemma4-e4b.q4-k-m</c>) and never name the upstream file format.
/// </summary>
internal sealed partial record FeedDefinition
{
    /// <summary>Schema version (1).</summary>
    public int SchemaVersion { get; init; } = 1;

    /// <summary>The models.</summary>
    public IReadOnlyList<FeedModelDefinition> Models { get; init; } = [];

    /// <summary>Resolves every variant against the catalog.</summary>
    /// <param name="catalog">The verified catalog.</param>
    /// <returns>The build plans, in definition order.</returns>
    /// <exception cref="ArgumentException">The definition is not valid (<see cref="Validate"/>).</exception>
    public IReadOnlyList<FeedBuildPlan> Plans(VerifiedCatalog catalog)
    {
        var problems = Validate(catalog);
        if (problems.Count > 0)
        {
            throw new ArgumentException($"The feed definition is not valid: {string.Join("; ", problems)}");
        }

        return [.. Models.SelectMany(model => model.Variants.Select(variant => Resolve(catalog, model, variant)!))];
    }

    /// <summary>
    /// The plans of build specs: <c>model</c> (every variant of the model) or <c>model:variant</c>, also accepted as the package id
    /// <c>model.variant</c>; ordered so that variants built from the same source follow each other.
    /// </summary>
    /// <param name="catalog">The verified catalog.</param>
    /// <param name="specs">The specs.</param>
    /// <returns>The plans, without duplicates.</returns>
    /// <exception cref="ArgumentException">A spec names no model or variant of the definition.</exception>
    public IReadOnlyList<FeedBuildPlan> Select(VerifiedCatalog catalog, IEnumerable<string> specs)
    {
        ArgumentNullException.ThrowIfNull(specs);
        var plans = Plans(catalog);
        var selected = new List<FeedBuildPlan>();
        foreach (var spec in specs)
        {
            var colon = spec.IndexOf(':', StringComparison.Ordinal);
            IEnumerable<FeedBuildPlan> matches = colon >= 0
                ? plans.Where(plan => plan.ModelId == spec[..colon] && plan.VariantId == spec[(colon + 1)..])
                : plans.Where(plan => plan.ModelId == spec || plan.PackageId == spec);
            var found = matches.ToList();
            if (found.Count == 0)
            {
                throw new ArgumentException($"The feed definition has no model or variant '{spec}' (models: {string.Join(", ", Models.Select(model => model.Id))}).");
            }

            selected.AddRange(found.Where(plan => !selected.Contains(plan)));
        }

        // Variants of one source next to each other, so a build can keep the converted source for the next one, and the variant that
        // publishes the converted source itself last (it may take the store's copy).
        var order = selected.Select(plan => plan.SourceKey).Distinct(StringComparer.Ordinal).ToList();
        return [.. selected.OrderBy(plan => order.IndexOf(plan.SourceKey)).ThenBy(plan => plan.Quantize is null ? 1 : 0)];
    }

    /// <summary>Checks the definition against the catalog.</summary>
    /// <param name="catalog">The verified catalog.</param>
    /// <returns>The problems (empty when valid).</returns>
    public IReadOnlyList<string> Validate(VerifiedCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        var problems = new List<string>();
        if (SchemaVersion != 1)
        {
            problems.Add($"schema version {SchemaVersion} is not supported");
        }

        var models = new HashSet<string>(StringComparer.Ordinal);
        foreach (var model in Models)
        {
            if (!ModelId().IsMatch(model.Id))
            {
                problems.Add($"'{model.Id}' is not a model id (lower case letters, digits, '.' and '-')");
            }
            else if (!models.Add(model.Id))
            {
                problems.Add($"model '{model.Id}' is defined twice");
            }

            if (FileFormat().IsMatch(model.Id))
            {
                problems.Add($"model id '{model.Id}' names a file format");
            }

            if (model.Variants.Count == 0)
            {
                problems.Add($"{model.Id} has no variants");
            }

            if (model.Variants.Count(variant => variant.Recommended) != 1)
            {
                problems.Add($"{model.Id} needs exactly one recommended variant");
            }

            var variants = new HashSet<string>(StringComparer.Ordinal);
            foreach (var variant in model.Variants)
            {
                var where = $"{model.Id}:{variant.Id}";
                if (!VariantId().IsMatch(variant.Id))
                {
                    problems.Add($"{where}: '{variant.Id}' is not a variant id (lower case letters, digits and '-')");
                }
                else if (!variants.Add(variant.Id))
                {
                    problems.Add($"{where} is defined twice");
                }

                if (FileFormat().IsMatch(variant.Id))
                {
                    problems.Add($"{where}: the variant id names a file format");
                }

                if (variant.Quantize is { } mix)
                {
                    if (QuantizationMix.TryGet(mix) is not { } known)
                    {
                        problems.Add($"{where}: '{mix}' is not a quantization mix");
                    }
                    else if (known.RequiresImportance && !variant.Calibrate)
                    {
                        problems.Add($"{where}: the {known.Name} mix needs an importance matrix (set 'calibrate')");
                    }
                }
                else if (variant.Calibrate)
                {
                    problems.Add($"{where}: 'calibrate' is only for variants Sharplight quantizes");
                }

                if (variant.Verified is { } verified && (variant.Quantize is null || string.IsNullOrWhiteSpace(verified)))
                {
                    problems.Add(variant.Quantize is null
                        ? $"{where}: 'verified' is only for variants Sharplight quantizes (the verification of a source's own weights is the catalog's)"
                        : $"{where}: 'verified' needs a note on the comparison");
                }

                if (variant.Quality is { } quality && !Sharplight.ModelFeed.PackageQualityTiers.All.Contains(quality, StringComparer.Ordinal))
                {
                    problems.Add($"{where}: '{quality}' is not a quality tier");
                }

                var entryId = variant.Entry ?? model.Entry;
                var entry = catalog.Entries.FirstOrDefault(candidate => candidate.Id == entryId);
                var sourceId = variant.Source ?? model.Source;
                if (entry is null)
                {
                    problems.Add($"{where}: the catalog has no entry '{entryId}'");
                }
                else if (!entry.IsInstallable)
                {
                    problems.Add($"{where}: catalog entry '{entryId}' is not installable (level {entry.Level}, {entry.Variants.Count} variant(s))");
                }
                else if (sourceId is null)
                {
                    problems.Add($"{where}: no source variant (set 'source' on the model or the variant)");
                }
                else if (entry.Variants.All(candidate => candidate.Id != sourceId))
                {
                    problems.Add($"{where}: catalog entry '{entryId}' has no variant '{sourceId}'");
                }
            }
        }

        return problems;
    }

    private static FeedBuildPlan? Resolve(VerifiedCatalog catalog, FeedModelDefinition model, FeedVariantDefinition definition)
    {
        var entry = catalog.Entries.First(candidate => candidate.Id == (definition.Entry ?? model.Entry));
        var source = entry.Variants.First(candidate => candidate.Id == (definition.Source ?? model.Source));
        var modelEntry = catalog.Entries.First(candidate => candidate.Id == model.Entry);
        var modelSource = model.Source is { } own ? modelEntry.Variants.FirstOrDefault(candidate => candidate.Id == own) : null;
        var mix = definition.Quantize is { } name ? QuantizationMix.TryGet(name) : null;
        var quantization = mix?.Name ?? source.Quantization;
        return new FeedBuildPlan
        {
            ModelId = model.Id,
            VariantId = definition.Id,
            ModelName = model.Name ?? modelEntry.Name,
            Source = CatalogInstallPlan.For(entry, source),
            Quantize = mix,
            Calibrate = mix is not null && definition.Calibrate,
            Verified = mix is null ? null : definition.Verified,
            Label = definition.Label ?? quantization ?? source.Label,
            Quantization = quantization,
            Quality = definition.Quality ?? (mix is null ? source.Quality : FeedBuildPlan.QualityOf(mix)),
            QualityNote = definition.QualityNote ?? (mix is null ? source.QualityNote : null),
            Recommended = definition.Recommended,
            Reference = model.Reference ?? modelEntry.ReferencePrecision ?? modelSource?.Quantization,
        };
    }

    [GeneratedRegex("^[a-z0-9][a-z0-9.-]*$")]
    private static partial Regex ModelId();

    [GeneratedRegex("^[a-z0-9][a-z0-9-]*$")]
    private static partial Regex VariantId();

    // Upstream formats that must not appear in feed ids (docs/model-feed.md "Feed models").
    [GeneratedRegex(@"(^|[.-])(gguf|safetensors|whispercpp|whisper-cpp|ggml|onnx|pytorch|diffusers|pt|st)($|[.-])")]
    private static partial Regex FileFormat();
}
