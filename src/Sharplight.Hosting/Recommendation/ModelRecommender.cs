namespace Sharplight.Hosting.Recommendation;

/// <summary>
/// Picks models for a machine from candidate metadata: the first role's model sized to the GPU (or the CPU when the GPU offers less), then
/// one model per further role in what memory is left. Candidates qualify by kind, task, memory figure and download size, never by id; the
/// roles' <see cref="RecommendationRole.Prefer"/> fragments rank families. Pure: the same candidates, machine and preferences give the same
/// recommendation. For a model already chosen, <see cref="IModelHostManager.PlanFit(HostedModelOptions, CancellationToken)"/> gives the exact
/// fit; this class decides before anything is downloaded.
/// </summary>
public sealed class ModelRecommender
{
    private const long Mebibyte = 1L << 20;

    private readonly RecommendationPreferences _preferences;

    /// <summary>Creates a recommender.</summary>
    /// <param name="preferences">The roles, ranking and limits.</param>
    public ModelRecommender(RecommendationPreferences preferences)
    {
        ArgumentNullException.ThrowIfNull(preferences);
        _preferences = preferences;
    }

    /// <summary>The preferences.</summary>
    public RecommendationPreferences Preferences => _preferences;

    /// <summary>Recommends models.</summary>
    /// <param name="candidates">The candidates (ids unique), including those only present as dependencies.</param>
    /// <param name="machine">The machine (<see cref="MachineProfile.Describe"/>).</param>
    /// <returns>The recommendation.</returns>
    public ModelRecommendation Recommend(IReadOnlyList<ModelCandidate> candidates, MachineProfile machine)
    {
        ArgumentNullException.ThrowIfNull(candidates);
        ArgumentNullException.ThrowIfNull(machine);
        var byId = new Dictionary<string, ModelCandidate>(StringComparer.Ordinal);
        foreach (var candidate in candidates)
        {
            byId.TryAdd(candidate.Id, candidate);
        }

        var usable = candidates.Where(candidate => candidate.CanRecommend).ToList();
        long cpuBudget = CpuBudget(machine);
        long gpuBudget = machine.HasGpu ? (long)(machine.GpuAvailableBytes * _preferences.GpuMemoryFraction) : 0;

        long budget = Math.Max(gpuBudget, cpuBudget);
        bool cpuOnly = gpuBudget < cpuBudget;
        if (usable.Count == 0)
        {
            return new ModelRecommendation
            {
                Outcome = RecommendationOutcome.NoCandidates,
                Message = "There is no model to recommend.",
                CpuOnly = cpuOnly,
                MemoryBudgetBytes = budget,
            };
        }

        long diskLeft = machine.FreeDiskBytes is { } free ? free - _preferences.DiskReserveMiB * Mebibyte : long.MaxValue;
        var counted = new HashSet<string>(StringComparer.Ordinal);
        var models = new List<RecommendedModel>();
        long remainingGpu = gpuBudget;
        var roles = _preferences.Roles;
        for (int index = 0; index < roles.Count; index++)
        {
            var role = roles[index];
            bool isPrimary = index == 0;
            if (!isPrimary && models.Count == 0)
            {
                break;
            }

            // A GPU that shares system memory draws on one pool with the CPU: the CPU allowance does not come on top of what the first model left.
            long limit = isPrimary ? budget : machine.GpuIsUnified ? remainingGpu : Math.Max(remainingGpu, cpuBudget);
            var pick = Choose(role, isPrimary, usable, byId, limit, diskLeft, counted);
            if (pick is null)
            {
                continue;
            }

            long memory = NeedOf(role, pick.Value.Candidate);
            bool onGpu = machine.HasGpu && memory <= (isPrimary ? gpuBudget : remainingGpu);
            if (onGpu)
            {
                remainingGpu -= memory;
            }

            foreach (string id in pick.Value.NewIds)
            {
                counted.Add(id);
            }

            diskLeft = diskLeft == long.MaxValue ? diskLeft : diskLeft - pick.Value.DownloadBytes;
            models.Add(new RecommendedModel(role.Name, pick.Value.Candidate, pick.Value.DownloadBytes, memory, onGpu, role.Preselected || isPrimary,
                EstimateTime(pick.Value.DownloadBytes), [.. pick.Value.NewIds.Where(id => id != pick.Value.Candidate.Id)]));
        }

        if (models.Count == 0)
        {
            bool diskTooSmall = DiskTooSmall(machine, budget, usable);
            return new ModelRecommendation
            {
                Outcome = RecommendationOutcome.NothingFits,
                DiskTooSmall = diskTooSmall,
                Message = diskTooSmall
                    ? $"There is not enough free disk space for a model ({SizeText.Format(machine.FreeDiskBytes ?? 0)} free where models are stored)."
                    : $"None of the models fits this machine's memory (about {SizeText.Format(budget)} available for a model).",
                CpuOnly = cpuOnly,
                MemoryBudgetBytes = budget,
            };
        }

        return new ModelRecommendation
        {
            Outcome = RecommendationOutcome.Recommended,
            Models = models,
            Reason = Reason(machine, roles[0], models[0], cpuBudget),
            CpuOnly = cpuOnly,
            MemoryBudgetBytes = budget,
        };
    }

    /// <summary>The time to download <paramref name="bytes"/> at the assumed connection speed.</summary>
    /// <param name="bytes">The download size.</param>
    /// <returns>The estimated time.</returns>
    public TimeSpan EstimateTime(long bytes)
    {
        double bytesPerSecond = Math.Max(0.1, _preferences.AssumedDownloadMbps) * 1_000_000 / 8;
        return TimeSpan.FromSeconds(Math.Max(0, bytes) / bytesPerSecond);
    }

    /// <summary>
    /// The memory a candidate of <paramref name="role"/> needs to run: its <see cref="ModelCandidate.DeviceBytes"/> plus, for a role with
    /// <see cref="RecommendationRole.ContextHeadroom"/> and a figure without a context part, room for the KV cache at the preferred context
    /// length (a share of the memory, at least a minimum).
    /// </summary>
    /// <param name="role">The role the candidate is chosen for.</param>
    /// <param name="candidate">The candidate.</param>
    /// <returns>The bytes.</returns>
    public long NeedOf(RecommendationRole role, ModelCandidate candidate)
    {
        ArgumentNullException.ThrowIfNull(role);
        ArgumentNullException.ThrowIfNull(candidate);
        long memory = candidate.DeviceBytes;
        if (!role.ContextHeadroom || candidate.MemoryIncludesContext)
        {
            return memory;
        }

        return memory + Math.Max(_preferences.KvHeadroomMinMiB * Mebibyte, (long)(memory * _preferences.KvHeadroomFraction));
    }

    private long CpuBudget(MachineProfile machine)
    {
        long cap = _preferences.CpuMaxMiB * Mebibyte;
        long available = machine.SystemAvailableBytes;
        return available <= 0 ? cap / 2 : Math.Min(cap, (long)(available * _preferences.CpuMemoryFraction));
    }

    private string Reason(MachineProfile machine, RecommendationRole role, RecommendedModel model, long cpuBudget)
    {
        string context = role.ContextHeadroom ? $", with room for a {_preferences.ContextTokens}-token context" : "";
        string need = SizeText.Format(model.MemoryBytes);
        if (model.OnGpu)
        {
            long total = machine.GpuMemoryBytes;
            long available = machine.GpuAvailableBytes;
            string shared = machine.GpuIsUnified ? ", shared with the system" : "";
            string of = machine.GpuFreeBytes is null && machine.GpuUsableBytes <= 0
                ? $"Fits in the {SizeText.Format(total)} of GPU memory{shared}"
                : $"Fits in {SizeText.Format(available)} free of {SizeText.Format(total)} GPU memory{shared}";
            return $"{of} (needs about {need}){context}.";
        }

        string pool = $"{SizeText.Format(Math.Min(machine.SystemAvailableBytes > 0 ? machine.SystemAvailableBytes : cpuBudget, cpuBudget))} of memory allowed for CPU models";
        string why = machine.HasGpu
            ? $"The GPU has only {SizeText.Format(machine.GpuAvailableBytes)} free, so this model runs on the CPU"
            : "No GPU found, so this model runs on the CPU";
        string withContext = role.ContextHeadroom ? $" with room for a {_preferences.ContextTokens}-token context" : "";
        return $"{why}: it needs about {need}{withContext} and fits in {pool} ({SizeText.Format(machine.SystemMemoryBytes)} system memory).";
    }

    private static bool Qualifies(RecommendationRole role, ModelCandidate candidate)
        => string.Equals(candidate.Kind, role.Kind, StringComparison.OrdinalIgnoreCase)
            && (role.Task is null || candidate.Tasks.Contains(role.Task, StringComparer.OrdinalIgnoreCase));

    private (ModelCandidate Candidate, long DownloadBytes, IReadOnlyList<string> NewIds)? Choose(RecommendationRole role, bool isPrimary, List<ModelCandidate> usable,
        Dictionary<string, ModelCandidate> byId, long memoryLimit, long diskLeft, HashSet<string> counted)
    {
        var candidates = usable
            .Where(candidate => Qualifies(role, candidate))
            .OrderBy(candidate => Rank(role, candidate))
            .ThenByDescending(candidate => NeedOf(role, candidate))
            .ThenBy(candidate => candidate.Id, StringComparer.Ordinal);
        long maxDownload = (role.MaxDownloadMiB > 0 ? role.MaxDownloadMiB : isPrimary ? _preferences.MaxDownloadMiB : 0) * Mebibyte;
        foreach (var candidate in candidates)
        {
            if (NeedOf(role, candidate) > memoryLimit || !TryCollect(candidate, byId, counted, out long download, out var newIds))
            {
                continue;
            }

            if (download > diskLeft || maxDownload > 0 && download > maxDownload)
            {
                continue;
            }

            return (candidate, download, newIds);
        }

        return null;
    }

    private static bool TryCollect(ModelCandidate candidate, Dictionary<string, ModelCandidate> byId, HashSet<string> counted, out long bytes, out IReadOnlyList<string> newIds)
    {
        var ids = new List<string>();
        bytes = 0;
        newIds = ids;
        var pending = new Stack<ModelCandidate>();
        pending.Push(candidate);
        while (pending.Count > 0)
        {
            var current = pending.Pop();
            if (counted.Contains(current.Id) || ids.Contains(current.Id))
            {
                continue;
            }

            ids.Add(current.Id);
            bytes += current.DownloadBytes;
            foreach (string dependency in current.Dependencies)
            {
                if (!byId.TryGetValue(dependency, out var required))
                {
                    return false;
                }

                pending.Push(required);
            }
        }

        return true;
    }

    private static int Rank(RecommendationRole role, ModelCandidate candidate)
    {
        string text = string.Join(' ', candidate.Family, candidate.Name, candidate.Architecture, candidate.Id);
        for (int index = 0; index < role.Prefer.Count; index++)
        {
            if (text.Contains(role.Prefer[index], StringComparison.OrdinalIgnoreCase))
            {
                return index;
            }
        }

        return role.Prefer.Count;
    }

    private bool DiskTooSmall(MachineProfile machine, long budget, List<ModelCandidate> usable)
    {
        if (_preferences.Roles.Count == 0 || machine.FreeDiskBytes is null)
        {
            return false;
        }

        var primary = _preferences.Roles[0];
        return usable.Any(candidate => string.Equals(candidate.Kind, primary.Kind, StringComparison.OrdinalIgnoreCase) && candidate.DeviceBytes <= budget);
    }
}
