using Sharplight.Hosting.Recommendation;
using Sharplight.ModelFeed.Index;
using Sharplight.ModelFeed.Resolution;
using Sharplight.Studio.Models;

namespace Sharplight.Studio.Services.FirstRun;

/// <summary>
/// Picks starter models from the feed's package metadata for a machine: a chat model sized to the GPU (or the CPU without one), then
/// optionally speech to text and text embeddings. The feed packages become <see cref="ModelCandidate"/>s of the public
/// <see cref="ModelRecommender"/> (Sharplight.Hosting), which qualifies them by kind, task, memory figure and size, never by id; the
/// preferences rank families. Pure: the same listing, machine and preferences give the same recommendation.
/// </summary>
internal sealed class StarterRecommender
{
    private readonly StarterPreferences _preferences;
    private readonly ModelRecommender _recommender;

    /// <param name="preferences">The ranking and limits.</param>
    public StarterRecommender(StarterPreferences preferences)
    {
        _preferences = preferences;
        _recommender = new ModelRecommender(ToRecommendation(preferences));
    }

    /// <summary>Recommends starter models.</summary>
    /// <param name="packages">The feed listing (empty offline without a saved copy).</param>
    /// <param name="machine">The machine.</param>
    /// <param name="environment">What package requirements are checked against.</param>
    public StarterRecommendation Recommend(IReadOnlyList<FeedPackageSummary> packages, MachineProfile machine, CompatibilityEnvironment environment)
    {
        var byId = new Dictionary<string, FeedPackageSummary>(StringComparer.Ordinal);
        foreach (var package in packages)
        {
            byId.TryAdd(package.Id, package);
        }

        var result = _recommender.Recommend([.. byId.Values.Select(package => ToCandidate(package, environment))], machine);
        string prompt = _preferences.ExamplePrompts.FirstOrDefault() ?? "";
        string message = result.Outcome switch
        {
            RecommendationOutcome.NoCandidates => "The model feed lists no packages this version of Studio can install.",
            RecommendationOutcome.NothingFits when result.DiskTooSmall =>
                $"There is not enough free disk space for a model ({ByteFormat.Format(machine.FreeDiskBytes ?? 0)} free where models are stored). Free some space or choose another storage location in the settings.",
            RecommendationOutcome.NothingFits =>
                $"None of the starter models fits this machine's memory (about {ByteFormat.Format(result.MemoryBudgetBytes)} available for a model). You can still browse the feed and the Hub for something smaller.",
            _ => "",
        };

        return new StarterRecommendation
        {
            Outcome = result.Outcome switch
            {
                RecommendationOutcome.Recommended => StarterOutcome.Recommended,
                RecommendationOutcome.NoCandidates => StarterOutcome.NoPackages,
                _ => StarterOutcome.NothingFits,
            },
            Items = [.. result.Models.Select(model => new StarterItem(Enum.Parse<StarterRole>(model.Role), byId[model.Candidate.Id], model.DownloadBytes,
                model.MemoryBytes, model.OnGpu, model.Preselected, model.DownloadTime))],
            Reason = result.Reason,
            Message = message,
            CpuOnly = result.CpuOnly,
            MemoryBudgetBytes = result.MemoryBudgetBytes,
            ExamplePrompt = prompt,
        };
    }

    /// <summary>The time to download <paramref name="bytes"/> at the assumed connection speed.</summary>
    /// <param name="bytes">The download size.</param>
    public TimeSpan EstimateTime(long bytes) => _recommender.EstimateTime(bytes);

    /// <summary>The recommender's preferences: the chat role first (it is sized to the machine and must be filled), the others in their order.</summary>
    /// <param name="preferences">Studio's starter preferences.</param>
    public static RecommendationPreferences ToRecommendation(StarterPreferences preferences) => new()
    {
        AssumedDownloadMbps = preferences.AssumedDownloadMbps,
        GpuMemoryFraction = preferences.GpuMemoryFraction,
        CpuMemoryFraction = preferences.CpuMemoryFraction,
        CpuMaxMiB = preferences.CpuMaxMiB,
        ContextTokens = preferences.ContextTokens,
        KvHeadroomFraction = preferences.KvHeadroomFraction,
        KvHeadroomMinMiB = preferences.KvHeadroomMinMiB,
        MaxDownloadMiB = preferences.MaxDownloadMiB,
        DiskReserveMiB = preferences.DiskReserveMiB,
        Roles =
        [
            .. preferences.Roles.Where(role => role.Role == StarterRole.Chat).Take(1)
                .Concat(preferences.Roles.Where(role => role.Role != StarterRole.Chat))
                .Select(role => new RecommendationRole
                {
                    Name = role.Role.ToString(),
                    Kind = role.Kind,
                    Task = role.Task,
                    Prefer = role.Prefer,
                    Preselected = role.Preselected,
                    MaxDownloadMiB = role.MaxDownloadMiB,
                    ContextHeadroom = role.Role == StarterRole.Chat,
                }),
        ],
    };

    /// <summary>
    /// A feed package as a candidate: its memory figure for one slot on the GPU (else its first figure, else its size), recommended only when it
    /// is listed and neither yanked nor deprecated and its requirements are met here.
    /// </summary>
    /// <param name="package">The package.</param>
    /// <param name="environment">What package requirements are checked against.</param>
    public static ModelCandidate ToCandidate(FeedPackageSummary package, CompatibilityEnvironment environment)
    {
        var memory = package.Requirements?.Memory ?? [];
        var requirement = memory.FirstOrDefault(entry => string.Equals(entry.Device, "gpu", StringComparison.OrdinalIgnoreCase)) ?? memory.FirstOrDefault();
        return new ModelCandidate(package.Id, package.Model?.Kind ?? "")
        {
            Tasks = package.Model?.Tasks ?? [],
            Family = package.Display?.Family,
            Name = package.Display?.Name,
            Architecture = package.Model?.Architecture,
            DownloadBytes = package.Size,
            MemoryBytes = requirement is not null ? requirement.TotalFor(1) : package.Size,
            MemoryIncludesContext = requirement?.PerSlotContext is not null,
            Dependencies = [.. package.Dependencies.Where(dependency => dependency.IsRequired).Select(dependency => dependency.Id)],
            CanRecommend = package.State?.Yanked is null && package.State?.Deprecated is null && package.State?.Listed != false && PackageCompatibility.Check(package.Requirements, environment).Count == 0,
        };
    }
}
