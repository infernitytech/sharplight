using Sharplight.ModelFeed.Index;

namespace Sharplight.ModelFeed.Sets;

/// <summary>
/// The model sets of a channel (<c>&lt;channel&gt;/catalog/sets.json</c>, docs/model-feed.md "Model sets"), in the publisher's order of
/// preference (the most capable first). Written at each publication from the feed's set definitions resolved against the same
/// publication's packages, and chained into the signed index by <see cref="FeedCatalogSummary.SetsDigest"/>.
/// </summary>
public sealed record FeedSetListing
{
    /// <summary>Schema version (1).</summary>
    public int SchemaVersion { get; init; } = 1;

    /// <summary>The sets, most preferred first.</summary>
    public IReadOnlyList<FeedModelSet> Sets { get; init; } = [];

    /// <summary>The sets for one purpose (<see cref="FeedSetPurposes"/>), in listing order.</summary>
    /// <param name="purpose">The purpose.</param>
    /// <returns>The sets.</returns>
    public IReadOnlyList<FeedModelSet> For(string purpose) => [.. Sets.Where(set => string.Equals(set.Purpose, purpose, StringComparison.Ordinal))];

    /// <summary>
    /// Resolves set definitions against a channel's packages: each component's package is <c>&lt;model&gt;.&lt;variant&gt;</c>, or the
    /// model's recommended variant (its only one when none is marked) without a variant; the package's latest version, size, memory on the
    /// set's device and version requirements are copied in, and the set's totals computed. A set with a required component the channel does
    /// not list (or lists as unlisted) is left out; an optional component that is missing is dropped from its set. Both are reported.
    /// </summary>
    /// <param name="definitions">The sets as defined (components need only role, model and optionally variant); order is kept.</param>
    /// <param name="packages">The channel's package summaries.</param>
    /// <returns>The listing and what was left out, as messages.</returns>
    /// <exception cref="FeedFormatException">A definition is invalid (id, purpose, device, no components, duplicate id).</exception>
    public static (FeedSetListing Listing, IReadOnlyList<string> Problems) Resolve(IEnumerable<FeedModelSet> definitions, IEnumerable<FeedPackageSummary> packages)
    {
        ArgumentNullException.ThrowIfNull(definitions);
        ArgumentNullException.ThrowIfNull(packages);
        var listed = packages.Where(package => package.State?.Listed != false).ToList();
        var byId = new Dictionary<string, FeedPackageSummary>(StringComparer.Ordinal);
        foreach (var package in listed)
        {
            byId.TryAdd(package.Id, package);
        }

        var byModel = listed.GroupBy(package => package.Group?.Id ?? package.Id, StringComparer.Ordinal)
            .ToDictionary(group => group.Key, group => group.ToList(), StringComparer.Ordinal);
        var problems = new List<string>();
        var sets = new List<FeedModelSet>();
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var definition in definitions)
        {
            Validate(definition);
            if (!ids.Add(definition.Id))
            {
                throw new FeedFormatException($"Model set '{definition.Id}' is defined twice.");
            }

            var components = new List<FeedSetComponent>();
            var complete = true;
            foreach (var component in definition.Components)
            {
                var package = Find(component, byId, byModel);
                if (package is null)
                {
                    var what = component.Variant is null ? component.Model : $"{component.Model}:{component.Variant}";
                    if (component.Optional)
                    {
                        problems.Add($"Model set '{definition.Id}': optional {component.Role} model {what} is not listed in the channel; left out of the set.");
                        continue;
                    }

                    problems.Add($"Model set '{definition.Id}': {component.Role} model {what} is not listed in the channel; the set is not listed.");
                    complete = false;
                    continue;
                }

                components.Add(component with
                {
                    Variant = package.Group?.Variant ?? component.Variant,
                    Package = package.Id,
                    Version = package.LatestVersion,
                    Name = package.Group?.Name ?? package.Display?.Name,
                    Size = package.Size,
                    Memory = MemoryOf(package, definition.Device),
                    Requirements = package.Requirements is { } requirements
                        ? new PackageRequirements { Server = requirements.Server, Engine = requirements.Engine, PackageFormat = requirements.PackageFormat }
                        : null,
                });
            }

            if (complete)
            {
                sets.Add(WithTotals(definition with { Components = components }));
            }
        }

        return (new FeedSetListing { Sets = sets }, problems);
    }

    /// <summary>The totals of a set from its resolved components (each package counted once).</summary>
    /// <param name="set">The set with resolved components.</param>
    /// <returns>The set with <see cref="FeedModelSet.RequiredDownload"/>, <see cref="FeedModelSet.RequiredMemory"/>, <see cref="FeedModelSet.Download"/>, <see cref="FeedModelSet.Memory"/> and <see cref="FeedModelSet.LargestComponentMemory"/> set.</returns>
    public static FeedModelSet WithTotals(FeedModelSet set)
    {
        ArgumentNullException.ThrowIfNull(set);
        var all = Distinct(set.Components);
        var required = Distinct(set.Components.Where(component => !component.Optional));
        return set with
        {
            RequiredDownload = required.Sum(component => component.Size),
            RequiredMemory = required.Sum(component => component.Memory),
            Download = all.Sum(component => component.Size),
            Memory = all.Sum(component => component.Memory),
            LargestComponentMemory = required.Select(component => component.Memory).DefaultIfEmpty(0).Max(),
        };
    }

    private static List<FeedSetComponent> Distinct(IEnumerable<FeedSetComponent> components) =>
        [.. components.Where(component => component.Package is not null).DistinctBy(component => component.Package, StringComparer.Ordinal)];

    private static FeedPackageSummary? Find(FeedSetComponent component, Dictionary<string, FeedPackageSummary> byId, Dictionary<string, List<FeedPackageSummary>> byModel)
    {
        if (component.Variant is { } variant)
        {
            return byId.GetValueOrDefault($"{component.Model}.{variant}");
        }

        if (!byModel.TryGetValue(component.Model, out var variants))
        {
            return null;
        }

        return variants.FirstOrDefault(package => package.Group?.Recommended == true) ?? (variants.Count == 1 ? variants[0] : null);
    }

    private static long MemoryOf(FeedPackageSummary package, string device)
    {
        var memory = package.Requirements?.Memory ?? [];
        var requirement = memory.FirstOrDefault(entry => string.Equals(entry.Device, device, StringComparison.OrdinalIgnoreCase))
            ?? memory.FirstOrDefault(entry => string.Equals(entry.Device, FeedSetDevices.Cpu, StringComparison.OrdinalIgnoreCase))
            ?? memory.FirstOrDefault();
        return requirement?.TotalFor(1) ?? package.Size;
    }

    private static void Validate(FeedModelSet set)
    {
        if (!FeedLayout.IsValidId(set.Id))
        {
            throw new FeedFormatException($"'{set.Id}' is not a valid model set id ([a-z0-9.-]).");
        }

        if (string.IsNullOrWhiteSpace(set.Purpose))
        {
            throw new FeedFormatException($"Model set '{set.Id}' has no purpose.");
        }

        if (set.Device is not (FeedSetDevices.Gpu or FeedSetDevices.Cpu))
        {
            throw new FeedFormatException($"Model set '{set.Id}': device '{set.Device}' is not '{FeedSetDevices.Gpu}' or '{FeedSetDevices.Cpu}'.");
        }

        if (!set.Components.Any(component => !component.Optional))
        {
            throw new FeedFormatException($"Model set '{set.Id}' has no required component.");
        }

        foreach (var component in set.Components)
        {
            if (string.IsNullOrWhiteSpace(component.Role) || !FeedLayout.IsValidId(component.Model) || (component.Variant is { } variant && !FeedLayout.IsValidId(variant)))
            {
                throw new FeedFormatException($"Model set '{set.Id}': a component needs a role and a valid model (and variant) id ('{component.Role}', '{component.Model}', '{component.Variant}').");
            }
        }
    }
}
