using Sharplight.Hosting.Fit;
using Sharplight.Hosting.Recommendation;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The public recommendation API (#662): <see cref="MachineProfile.Describe"/> on provider-neutral devices and <see cref="ModelRecommender"/>
/// on candidate metadata, plus the fit helpers Studio moved into Sharplight.Hosting.
/// </summary>
public sealed class ModelRecommenderTests
{
    private const long GiB = 1L << 30;

    private static readonly RecommendationPreferences s_preferences = new()
    {
        Roles =
        [
            new RecommendationRole { Name = "chat", Kind = "text-generation", Task = "chat", Prefer = ["qwen", "llama"], ContextHeadroom = true },
            new RecommendationRole { Name = "speech", Kind = "speech-recognition", Preselected = true, MaxDownloadMiB = 1024 },
        ],
    };

    private static ModelCandidate Chat(string id, double gib, string family = "Qwen3", bool includesContext = false) => new(id, "text-generation")
    {
        Tasks = ["chat"],
        Family = family,
        DownloadBytes = (long)(gib * GiB),
        MemoryBytes = (long)(gib * GiB),
        MemoryIncludesContext = includesContext,
    };

    private static readonly ModelCandidate[] s_candidates =
    [
        Chat("qwen-small", 1.0),
        Chat("qwen-medium", 5.0),
        Chat("qwen-large", 18.0),
        Chat("llama-large", 20.0, "Llama"),
        new("whisper", "speech-recognition") { DownloadBytes = GiB / 2 },
    ];

    private static MachineProfile Gpu(long vramGib, long ramGib = 64, long? diskGib = 500)
        => new("Test GPU", vramGib * GiB, "gpu:0", 1, ramGib * GiB, diskGib * GiB);

    [Fact]
    public void ThePrimaryRole_IsSizedToTheGpu_AndTheOthersShareWhatIsLeft()
    {
        var recommendation = new ModelRecommender(s_preferences).Recommend(s_candidates, Gpu(8));

        Assert.Equal(RecommendationOutcome.Recommended, recommendation.Outcome);
        Assert.Equal(["qwen-medium", "whisper"], recommendation.Models.Select(model => model.Candidate.Id));
        var chat = recommendation.Models[0];
        Assert.Equal("chat", chat.Role);
        Assert.True(chat.OnGpu);
        Assert.True(chat.Preselected);
        Assert.Equal(5 * GiB + (long)(5 * GiB * 0.12), chat.MemoryBytes);
        Assert.False(recommendation.CpuOnly);
        Assert.Contains("4096-token context", recommendation.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void PreferredFamilies_RankBeforeLargerModels()
    {
        var recommendation = new ModelRecommender(s_preferences).Recommend(s_candidates, Gpu(32));

        Assert.Equal("qwen-large", recommendation.Models[0].Candidate.Id);
    }

    [Fact]
    public void AFigureWithItsContext_GetsNoHeadroom()
    {
        var recommender = new ModelRecommender(s_preferences);

        Assert.Equal(5 * GiB, recommender.NeedOf(s_preferences.Roles[0], Chat("x", 5, includesContext: true)));
        Assert.Equal(GiB / 2, recommender.NeedOf(s_preferences.Roles[1], s_candidates[^1]));
    }

    [Fact]
    public void WithoutAGpu_TheCpuAllowanceSizesTheModel()
    {
        var machine = new MachineProfile(null, 0, null, 0, 16 * GiB, 500 * GiB);

        var recommendation = new ModelRecommender(s_preferences).Recommend(s_candidates, machine);

        Assert.True(recommendation.CpuOnly);
        Assert.Equal("qwen-small", recommendation.Models[0].Candidate.Id);
        Assert.False(recommendation.Models[0].OnGpu);
        Assert.Contains("No GPU found", recommendation.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void Dependencies_AreDownloadedOnce_AndMayBeCandidatesThatAreNotRecommended()
    {
        ModelCandidate[] candidates =
        [
            Chat("qwen-medium", 5.0) with { Dependencies = ["shared-tokenizer"] },
            new("shared-tokenizer", "tokenizer") { DownloadBytes = GiB, CanRecommend = false },
            new("whisper", "speech-recognition") { DownloadBytes = GiB / 4, Dependencies = ["shared-tokenizer"] },
        ];

        var recommendation = new ModelRecommender(s_preferences).Recommend(candidates, Gpu(8));

        Assert.Equal(6 * GiB, recommendation.Models[0].DownloadBytes);
        Assert.Equal(["shared-tokenizer"], recommendation.Models[0].DependencyIds);
        Assert.Equal(GiB / 4, recommendation.Models[1].DownloadBytes);
        Assert.Empty(recommendation.Models[1].DependencyIds);
    }

    [Fact]
    public void AMissingDependency_RulesTheCandidateOut()
    {
        ModelCandidate[] candidates = [Chat("qwen-medium", 5.0) with { Dependencies = ["absent"] }, Chat("qwen-small", 1.0)];

        var recommendation = new ModelRecommender(s_preferences).Recommend(candidates, Gpu(8));

        Assert.Equal("qwen-small", recommendation.Models[0].Candidate.Id);
    }

    [Fact]
    public void NothingRecommendable_AndNothingFitting_AreTold()
    {
        var recommender = new ModelRecommender(s_preferences);

        Assert.Equal(RecommendationOutcome.NoCandidates, recommender.Recommend([], Gpu(8)).Outcome);
        Assert.Equal(RecommendationOutcome.NoCandidates, recommender.Recommend([Chat("x", 1) with { CanRecommend = false }], Gpu(8)).Outcome);

        var memory = recommender.Recommend([Chat("huge", 40)], Gpu(8));
        Assert.Equal(RecommendationOutcome.NothingFits, memory.Outcome);
        Assert.False(memory.DiskTooSmall);
        Assert.Contains("memory", memory.Message, StringComparison.Ordinal);

        var disk = recommender.Recommend(s_candidates, Gpu(32, diskGib: 2));
        Assert.Equal(RecommendationOutcome.NothingFits, disk.Outcome);
        Assert.True(disk.DiskTooSmall);
        Assert.Contains("disk space", disk.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheDownloadTime_FollowsTheAssumedSpeed()
    {
        var recommender = new ModelRecommender(s_preferences with { AssumedDownloadMbps = 80 });

        Assert.Equal(TimeSpan.FromSeconds(100), recommender.EstimateTime(1_000_000_000));
    }

    [Fact]
    public void Describe_PrefersADiscreteGpu_AndReadsLiveMemory()
    {
        MachineDevice[] devices =
        [
            new("vulkan:0", "Integrated", true, 32 * GiB, IsUnified: true),
            new("vulkan:1", "Discrete", true, 8 * GiB),
            new("cpu:0", "CPU", false, 32 * GiB),
        ];
        DeviceMemory[] memory =
        [
            new("vulkan:1", "Discrete", true, 8 * GiB, 6 * GiB, true, 8 * GiB),
            new("cpu:0", "CPU", false, 32 * GiB, 20 * GiB, true),
        ];

        var machine = MachineProfile.Describe(devices, memory, 100 * GiB);

        Assert.Equal("vulkan:1", machine.GpuDeviceId);
        Assert.Equal(2, machine.GpuCount);
        Assert.False(machine.GpuIsUnified);
        Assert.Equal(6 * GiB, machine.GpuAvailableBytes);
        Assert.Equal(20 * GiB, machine.SystemFreeBytes);
        Assert.Equal(100 * GiB, machine.FreeDiskBytes);
        Assert.True(machine.SystemMemoryBytes is > 0 and <= 32 * GiB);
    }

    [Fact]
    public void MachineDevice_ComesFromTheProvidersDescription()
    {
        var device = MachineDevice.From("vulkan:0", new DeviceInfo { Provider = "vulkan", Index = 0, Name = "iGPU", Kind = DeviceKind.IntegratedGpu, TotalMemory = 4 * GiB });

        Assert.Equal(new MachineDevice("vulkan:0", "iGPU", true, 4 * GiB, true), device);
        Assert.False(MachineDevice.From("cpu:0", new DeviceInfo { Provider = "cpu", Index = 0, Name = "CPU", Kind = DeviceKind.Cpu }).IsGpu);
    }

    [Fact]
    public void FreeDiskSpace_ReadsTheNearestExistingFolder()
    {
        Assert.True(MachineProfile.FreeDiskSpace(Path.Combine(Path.GetTempPath(), "sharplight-not-there", "store")) > 0);
    }

    [Fact]
    public async Task ContextSizer_FindsTheLongestContextThatFits()
    {
        var candidates = ContextSizer.Candidates(40000, include: 3000);

        Assert.Equal([2048, 3000, 4096, 8192, 16384, 32768, 40000], candidates);
        Assert.Equal(16384, await ContextSizer.LongestAsync(candidates, context => Task.FromResult(context <= 20000)));
        Assert.Null(await ContextSizer.LongestAsync(candidates, _ => Task.FromResult(false)));
    }

    [Fact]
    public void FootprintEstimate_UsesTheDimensionsWhenKnown()
    {
        var known = FootprintEstimate.Approximate(5 * GiB, 8192, 1, "f16", 512, layers: 36, kvElementsPerTokenLayer: 2048, hiddenSize: 4096, vocabularySize: 151936);
        var q8 = FootprintEstimate.Approximate(5 * GiB, 8192, 1, "q8_0", 512, layers: 36, kvElementsPerTokenLayer: 2048, hiddenSize: 4096, vocabularySize: 151936);
        var unknown = FootprintEstimate.Approximate(10 * GiB, 8192, 2, "f16", 512);

        Assert.Equal(5 * GiB, known.WeightBytes);
        Assert.Equal(36L * 2048 * 8192 * 2, known.StateBytes);
        Assert.Equal((long)(known.StateBytes * (34.0 / 32) / 2), q8.StateBytes);
        Assert.Equal((long)(GiB * 2.0), unknown.StateBytes);
    }

    [Fact]
    public void FitAdvice_ReadsExpertOffloadAndDiskFromAPlan()
    {
        var footprint = new ModelFootprint(40 * GiB, GiB, GiB);
        var report = FitPlanner.Plan(new FitQuery
        {
            Footprint = footprint,
            Targets = [new DeviceMemory("gpu:0", "GPU", true, 16 * GiB, 16 * GiB, true)],
            SystemMemory = new DeviceMemory("cpu:0", "CPU", false, 32 * GiB, 16 * GiB, true),
            CpuOffload = true,
            ExpertsOnDisk = true,
        });

        Assert.True(report.ExpertsFromDisk);
        long disk = FitAdvice.DiskBytes(report);
        Assert.True(disk > 0);
        Assert.Equal(FitAdvice.AssumedDiskBytesPerSecond / (disk * 0.1), FitAdvice.DiskTokensPerSecond(report, 0.1));
        Assert.Null(FitAdvice.DiskTokensPerSecond(report, 0));
        Assert.False(FitAdvice.IsExpertOffload(report, 0));
    }
}
