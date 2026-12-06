using System.Globalization;
using Sharplight.Hosting;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Samples.Hub;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>
/// Turns the <c>serve</c> command line, and the optional hosting JSON file of <c>--config</c>, into <see cref="SharplightHostingOptions"/>.
/// The file's settings are the base; options given on the command line win (model defaults only when they differ from the command
/// line's built-in defaults, so a file's <c>defaults</c> object is not overwritten by unspecified options).
/// </summary>
internal static class HostingOptionsBuilder
{
    /// <exception cref="SampleException">The configuration is unreadable, a model setting is invalid or model names collide.</exception>
    public static SharplightHostingOptions Build(ServeSettings settings)
    {
        var options = settings.ConfigPath is { } path ? Load(path) : new SharplightHostingOptions();
        bool fromFile = settings.ConfigPath is not null;
        ApplyDefaults(options.Defaults, settings, fromFile);

        options.ReserveBytes = settings.VramReserveBytes ?? options.ReserveBytes;
        options.BudgetBytes = settings.VramBudgetBytes ?? options.BudgetBytes;
        options.MaxLoadedModels = settings.MaxLoadedModels ?? options.MaxLoadedModels;
        options.OnDemand |= settings.OnDemand;
        options.RestartExitCode = settings.RestartExitCode ?? options.RestartExitCode;
        options.CpuThreads = settings.Runtime.Threads ?? options.CpuThreads;
        foreach (var feature in settings.Runtime.DisabledFeatures.Where(feature => !options.DisabledFeatures.Contains(feature)))
        {
            options.DisabledFeatures.Add(feature);
        }

        foreach (var (name, value) in settings.Runtime.FeatureToggles ?? new Dictionary<string, string>())
        {
            // The file may spell the same toggle without its prefix.
            foreach (var other in options.FeatureToggles.Keys.Where(key => FeatureToggles.IsValidName(key) && FeatureToggles.ParseAssignment(key + "=").Key == name).ToList())
            {
                options.FeatureToggles.Remove(other);
            }

            options.FeatureToggles[name] = value;
        }

        var models = new List<HostedModelOptions>();
        foreach (var positional in settings.PositionalModels)
        {
            models.Add(new HostedModelOptions
            {
                Name = settings.PositionalModelName ?? DefaultName(positional),
                Path = positional,
                Workers = settings.Workers is { Count: > 0 } workers ? [.. workers] : null,
                Auxiliary = settings.AudioTowerPath is { } tower ? new Dictionary<string, string>(StringComparer.Ordinal) { [AuxiliaryRoles.Audio] = tower } : null,
            });
        }

        models.AddRange(settings.ModelArguments.Select(ModelSpecParser.Parse));
        models.AddRange(options.Models);
        EnsureValid(models);
        options.Models = models;
        return options;
    }

    /// <summary>
    /// The hosting device (<see cref="DeviceSpecifications"/>) the command line names: <c>--provider</c> with <c>--device</c> is a device id
    /// (e.g. <c>cuda:0</c>), an index alone a GPU of the default provider; without an index the provider's preferred GPU is used.
    /// </summary>
    public static string DeviceSpecification(RuntimeSettings runtime)
    {
        if (runtime.UseCpu)
        {
            return DeviceSpecifications.Cpu;
        }

        var index = runtime.DeviceIndex?.ToString(CultureInfo.InvariantCulture);
        return runtime.ProviderName is { } provider
            ? index is null ? provider : $"{provider}:{index}"
            : index ?? DeviceSpecifications.Gpu;
    }

    private static SharplightHostingOptions Load(string path)
    {
        try
        {
            return ModelHostingJson.Load(path);
        }
        catch (Exception error) when (error is FileNotFoundException or FormatException)
        {
            throw new SampleException(error.Message, error);
        }
    }

    private static void ApplyDefaults(HostedModelTuning defaults, ServeSettings settings, bool fromFile)
    {
        var runtime = settings.Runtime;
        bool explicitDevice = runtime.UseCpu || runtime.DeviceIndex is not null || runtime.ProviderName is not null;
        if (!fromFile || explicitDevice)
        {
            defaults.Device = DeviceSpecification(runtime);
        }

        defaults.ContextLength = Pick(fromFile, runtime.ContextLength, RuntimeOptionSet.DefaultContextLength, defaults.ContextLength);
        defaults.BatchTokens = Pick(fromFile, runtime.BatchTokens, RuntimeOptionSet.DefaultBatchTokens, defaults.BatchTokens);
        defaults.Slots = Pick(fromFile, settings.Slots, ServeOptionSet.DefaultSlots, defaults.Slots);
        defaults.MaxQueue = Pick(fromFile, settings.MaxQueue, ServeOptionSet.DefaultMaxQueue, defaults.MaxQueue);
        defaults.PrefillChunk = Pick(fromFile, settings.PrefillChunk, ServeOptionSet.DefaultPrefillChunk, defaults.PrefillChunk);
        defaults.NgramDraftTokens = Pick(fromFile, settings.NgramDraftTokens, 0, defaults.NgramDraftTokens);
        defaults.MtpDraftTokens = Pick(fromFile, settings.MtpDraftTokens, 0, defaults.MtpDraftTokens);
        defaults.SpeculationMaxBatch = Pick(fromFile, settings.SpeculationMaxBatch, ServeOptionSet.DefaultSpeculationMaxBatch, defaults.SpeculationMaxBatch);
        defaults.KvCacheType = runtime.KvCacheType?.Name ?? defaults.KvCacheType;
        defaults.CpuOffload = On(runtime.CpuOffload, defaults.CpuOffload);
        defaults.Lazy = On(settings.Lazy, defaults.Lazy);
        defaults.IdleTimeout = settings.IdleTimeoutSeconds is { } idle ? TimeSpan.FromSeconds(idle) : defaults.IdleTimeout;
        defaults.MatrixPrecision = runtime.MatrixPrecision ?? defaults.MatrixPrecision;
        defaults.BatchInvariant = runtime.BatchInvariant ?? defaults.BatchInvariant;
        defaults.PackageGraphs = runtime.PackageGraphs ?? defaults.PackageGraphs;
        defaults.AudioFeatureExtraction = runtime.AudioFeatureExtraction ?? defaults.AudioFeatureExtraction;
        defaults.WarmUp = runtime.WarmUp ?? defaults.WarmUp;
        ApplyExperts(defaults.Experts ??= new(), runtime);
        defaults.StepTokens = settings.StepTokens ?? defaults.StepTokens;
        defaults.MinStepTokens = settings.MinStepTokens ?? defaults.MinStepTokens;
        defaults.MaxInterTokenLatency = settings.MaxItlMs is > 0 ? TimeSpan.FromMilliseconds(settings.MaxItlMs.Value) : defaults.MaxInterTokenLatency;
        defaults.MaxStepStretch = settings.MaxStepStretch is >= 0 ? settings.MaxStepStretch : defaults.MaxStepStretch;
        defaults.MaxWaveHold = settings.MaxWaveHoldMs is > 0 ? TimeSpan.FromMilliseconds(settings.MaxWaveHoldMs.Value) : defaults.MaxWaveHold;
        defaults.KvAdmission = settings.KvAdmission ?? defaults.KvAdmission;
        defaults.KvCacheTokens = settings.KvCacheTokens ?? defaults.KvCacheTokens;
        defaults.PrefixCache = settings.NoPrefixCache ? false : defaults.PrefixCache;
        defaults.KvStateSnapshots = settings.KvStateSnapshots ?? defaults.KvStateSnapshots;
        defaults.MicroBatches = settings.MicroBatches ?? defaults.MicroBatches;
        defaults.Projector = settings.MmprojPath ?? defaults.Projector;
        defaults.ChatTemplate = settings.ChatTemplatePath ?? defaults.ChatTemplate;
    }

    /// <summary>Sets what the command line chose about experts on <paramref name="experts"/>; what it left open keeps the value already there (a hosting file's).</summary>
    public static void ApplyExperts(HostedExpertOptions experts, RuntimeSettings runtime)
    {
        if (runtime.ExpertsOnDisk)
        {
            experts.OnDisk = true;
        }

        experts.CacheBytes = runtime.ExpertCacheBytes ?? experts.CacheBytes;
        experts.HostReserveBytes = runtime.ExpertHostReserveBytes ?? experts.HostReserveBytes;
        experts.ReadDepth = runtime.ExpertReadDepth ?? experts.ReadDepth;
        experts.PredictionLayers = runtime.ExpertPredictionLayers ?? experts.PredictionLayers;
        experts.Reader = runtime.ExpertReader ?? experts.Reader;
        experts.CachePolicy = runtime.ExpertCachePolicy ?? experts.CachePolicy;
        experts.SplitFromLayers = runtime.SplitExperts ?? experts.SplitFromLayers;
        experts.ReproducibleDecode = runtime.ReproducibleDecode ?? experts.ReproducibleDecode;
        if (!runtime.ExpertPrefillOnDevices)
        {
            experts.PrefillOnDevices = false;
        }
    }

    /// <summary>The command-line value, unless a file is read and the value is the command line's own default.</summary>
    private static T? Pick<T>(bool fromFile, T commandLine, T commandLineDefault, T? file)
        where T : struct
    {
        return fromFile && EqualityComparer<T>.Default.Equals(commandLine, commandLineDefault) ? file : commandLine;
    }

    /// <summary>True when a command-line switch is given, else the file's setting.</summary>
    private static bool? On(bool commandLine, bool? file) => commandLine ? true : file;

    /// <summary>A file's name without extension; a stored or Hub model keeps the name it was given by.</summary>
    private static string DefaultName(string model)
    {
        return ModelResolver.IsLocalPath(model) ? Path.GetFileNameWithoutExtension(model.TrimEnd('/', '\\')) : model;
    }

    private static void EnsureValid(List<HostedModelOptions> models)
    {
        foreach (var model in models.Where(model => string.IsNullOrWhiteSpace(model.Name) || string.IsNullOrWhiteSpace(model.Path)))
        {
            throw new SampleException($"Every model needs a name and a path (got name '{model.Name}', path '{model.Path}').");
        }

        var duplicate = models.GroupBy(model => model.Name).FirstOrDefault(group => group.Count() > 1);
        if (duplicate is not null)
        {
            throw new SampleException($"Model names must be unique; '{duplicate.Key}' is used more than once.");
        }
    }
}
