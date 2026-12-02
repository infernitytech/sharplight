namespace Sharplight.Runtime;

/// <summary>
/// Checks stored artifact sets against an opened device without compiling anything: per set whether the device uses it, whether it is
/// stale (built for this device but another driver or OS build, kernel ABI or compiler) or meant for another device, with the keys that
/// differ; and per device target whether a load would find stored entries or compile. Provider-neutral: it compares descriptors with the
/// device's <see cref="IComputeDevice.ArtifactTargets"/> by the same rules the loads use (<see cref="ArtifactTarget.Matches"/> for the
/// model's sets, the exact descriptor for the store's). For a package see <c>ModelPackage.CheckArtifacts</c>.
/// </summary>
public static class ArtifactCompatibility
{
    /// <summary>Reasons that leave a set built for this device unusable: what changes with a driver, OS or Sharplight update.</summary>
    private static readonly HashSet<ArtifactMismatchReason> s_staleReasons =
        [ArtifactMismatchReason.Driver, ArtifactMismatchReason.KernelAbi, ArtifactMismatchReason.Compiler];

    /// <summary>Checks the artifact sets stored with a model (e.g. <c>ModelSource.CompilationCaches</c>) and the device's artifact store.</summary>
    /// <param name="device">An opened device.</param>
    /// <param name="model">The model's stored sets, or <see langword="null"/> (a GGUF, Hugging Face or ONNX model: the store only).</param>
    /// <param name="includeStore">Whether to check the sets of the device's <see cref="IComputeDevice.ArtifactStore"/> too.</param>
    public static ArtifactCompatibilityReport Check(IComputeDevice device, ICompilationCacheStore? model, bool includeStore = true)
        => Check(device, model?.ArtifactSets.Select(s => s.Descriptor), includeStore);

    /// <summary>Checks artifact sets given by their descriptors (e.g. a package's <c>ArtifactSetInfo.Descriptor</c>) and the device's artifact store.</summary>
    /// <param name="device">An opened device.</param>
    /// <param name="modelSets">Descriptors of the sets stored with the model, or <see langword="null"/> for none.</param>
    /// <param name="includeStore">Whether to check the sets of the device's <see cref="IComputeDevice.ArtifactStore"/> too (those of the
    /// device's provider; the store also holds sets of the other devices the user ran).</param>
    public static ArtifactCompatibilityReport Check(IComputeDevice device, IEnumerable<IReadOnlyDictionary<string, string>>? modelSets, bool includeStore = true)
    {
        ArgumentNullException.ThrowIfNull(device);
        var targets = device.ArtifactTargets;
        var sets = new List<ArtifactSetCompatibility>();
        foreach (var descriptor in modelSets ?? [])
        {
            sets.Add(CheckModelSet(device, descriptor));
        }

        var storeIds = new HashSet<string>(StringComparer.Ordinal);
        if (includeStore && device.ArtifactStore is { } store)
        {
            foreach (var set in store.ArtifactSets.Where(s => ArtifactDescriptor.Get(s.Descriptor, ArtifactDescriptorKeys.Provider) == device.Info.Provider))
            {
                var checkedSet = CheckStoreSet(device, set.Descriptor);
                sets.Add(checkedSet);
                storeIds.Add(checkedSet.Id);
            }
        }

        var outlook = targets.Select(t => new ArtifactTargetOutlook(t,
            [.. sets.Where(s => s.Source == ArtifactSetSource.Model && s.Status == ArtifactSetStatus.Usable && UsedFor(device, s, t)).Select(s => s.Id).Reverse()],
            storeIds.Contains(t.Id))).ToList();
        return new ArtifactCompatibilityReport(device.Info, sets, outlook);
    }

    /// <summary>
    /// The ids of the model's sets that are stale for at least one of <paramref name="reports"/>' devices and usable for none of them:
    /// what a prune drops. Sets for devices not checked (other GPUs, other providers) are never among them.
    /// </summary>
    /// <param name="reports">Reports of the same model's sets on one or more devices.</param>
    public static IReadOnlySet<string> StaleModelSets(IEnumerable<ArtifactCompatibilityReport> reports)
    {
        ArgumentNullException.ThrowIfNull(reports);
        var model = reports.SelectMany(r => r.Sets).Where(s => s.Source == ArtifactSetSource.Model).ToList();
        var usable = model.Where(s => s.Status == ArtifactSetStatus.Usable).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
        return model.Where(s => s.Status == ArtifactSetStatus.Stale && !usable.Contains(s.Id)).Select(s => s.Id).ToHashSet(StringComparer.Ordinal);
    }

    /// <summary>The id a package gives a set: <see cref="ArtifactDescriptor.Id"/>, or the device target of a version 1 kernel set.</summary>
    /// <param name="descriptor">The set's descriptor.</param>
    public static string IdOf(IReadOnlyDictionary<string, string> descriptor)
        => IsLegacy(descriptor) ? ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Target) : ArtifactDescriptor.Id(descriptor);

    private static bool IsLegacy(IReadOnlyDictionary<string, string> descriptor)
        => ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Tier) == ArtifactTiers.Mixed;

    private static bool UsedFor(IComputeDevice device, ArtifactSetCompatibility set, ArtifactTarget target)
        => set.Target == target || (set.Target is null && set.Tier == ArtifactTiers.Mixed && set.Provider == target.Provider && target.Provider == device.Info.Provider);

    private static ArtifactSetCompatibility CheckModelSet(IComputeDevice device, IReadOnlyDictionary<string, string> descriptor)
    {
        string id = IdOf(descriptor);
        if (IsLegacy(descriptor))
        {
            // Version 1 kernel sets: consulted for every tier when their target is the device's v1 compilation target.
            string target = ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Target);
            bool ours = ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Provider) == device.Info.Provider && device.ArtifactTargets.Count > 0;
            return ours && target == device.CompilationTarget
                ? new(ArtifactSetSource.Model, id, descriptor, ArtifactSetStatus.Usable, null, [])
                : new(ArtifactSetSource.Model, id, descriptor, ArtifactSetStatus.OtherDevice, null,
                    [new ArtifactKeyMismatch(ArtifactDescriptorKeys.Target, ArtifactMismatchReason.CodeTarget, target, device.CompilationTarget)]);
        }

        return Classify(ArtifactSetSource.Model, id, device, descriptor, t => t.Matches(descriptor) && !CompilerDiffers(t, descriptor) ? [] : Differences(t, descriptor, ModelKeys(t)));
    }

    private static ArtifactSetCompatibility CheckStoreSet(IComputeDevice device, IReadOnlyDictionary<string, string> descriptor)
    {
        string id = ArtifactDescriptor.Id(descriptor);
        // The device reads the store's set of its exact descriptor only.
        return Classify(ArtifactSetSource.Store, id, device, descriptor,
            t => t.Id == id ? [] : Differences(t, descriptor, t.Descriptor.Keys.Union(descriptor.Keys, StringComparer.Ordinal)));
    }

    /// <summary>The keys a model set is compared on: the target's match keys, and the compiler where the target records one (entry keys include it).</summary>
    private static IEnumerable<string> ModelKeys(ArtifactTarget target)
        => target.Descriptor.ContainsKey(ArtifactDescriptorKeys.Compiler) ? target.MatchKeys.Append(ArtifactDescriptorKeys.Compiler).Distinct(StringComparer.Ordinal) : target.MatchKeys;

    private static bool CompilerDiffers(ArtifactTarget target, IReadOnlyDictionary<string, string> descriptor)
        => target.Descriptor.TryGetValue(ArtifactDescriptorKeys.Compiler, out var mine)
            && (!descriptor.TryGetValue(ArtifactDescriptorKeys.Compiler, out var theirs) || mine != theirs);

    private static List<ArtifactKeyMismatch> Differences(ArtifactTarget target, IReadOnlyDictionary<string, string> descriptor, IEnumerable<string> keys)
    {
        var list = new List<ArtifactKeyMismatch>();
        foreach (string key in keys.Order(StringComparer.Ordinal))
        {
            string? mine = target.Descriptor.TryGetValue(key, out var m) ? m : null;
            string? theirs = descriptor.TryGetValue(key, out var t) ? t : null;
            if (mine != theirs)
            {
                list.Add(new ArtifactKeyMismatch(key, ArtifactKeyMismatch.ReasonOf(key), theirs, mine));
            }
        }

        return list;
    }

    private static ArtifactSetCompatibility Classify(ArtifactSetSource source, string id, IComputeDevice device, IReadOnlyDictionary<string, string> descriptor,
        Func<ArtifactTarget, List<ArtifactKeyMismatch>> compare)
    {
        string provider = ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Provider);
        string tier = ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Tier);
        string kind = ArtifactDescriptor.Get(descriptor, ArtifactDescriptorKeys.Kind);
        var candidates = device.ArtifactTargets.Where(t => t.Provider == provider && t.Tier == tier && t.Kind == kind).ToList();
        if (candidates.Count == 0)
        {
            return provider == device.Info.Provider
                ? new(source, id, descriptor, ArtifactSetStatus.NotApplicable, null, [])
                : new(source, id, descriptor, ArtifactSetStatus.OtherDevice, null,
                    [new ArtifactKeyMismatch(ArtifactDescriptorKeys.Provider, ArtifactMismatchReason.Other, provider, device.Info.Provider)]);
        }

        ArtifactSetCompatibility? best = null;
        foreach (var target in candidates)
        {
            var mismatches = compare(target);
            var status = mismatches.Count == 0 ? ArtifactSetStatus.Usable
                : mismatches.All(m => s_staleReasons.Contains(m.Reason)) ? ArtifactSetStatus.Stale
                : ArtifactSetStatus.OtherDevice;
            if (best is null || status < best.Status)
            {
                best = new(source, id, descriptor, status, target, mismatches);
            }
        }

        return best!;
    }
}
