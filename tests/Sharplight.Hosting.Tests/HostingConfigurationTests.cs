using System.Text;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Hosting.Fit;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The hosting options from configuration (<c>AddSharplightHosting(IConfiguration)</c>, #1087): the JSON form of docs/hosting.md as configuration keys,
/// with sizes, spans and enums as in JSON, unknown keys as errors, and the shared tuning shape of a model and the defaults.
/// </summary>
public sealed class HostingConfigurationTests
{
    private const long GiB = 1L << 30;

    private static SharplightHostingOptions Bind(IConfiguration configuration, Action<SharplightHostingOptions>? configure = null)
    {
        var services = new ServiceCollection();
        if (configure is not null)
        {
            services.AddOptions<SharplightHostingOptions>().Configure(configure);
        }

        services.AddSharplightHosting(configuration);
        using var provider = services.BuildServiceProvider();
        return provider.GetRequiredService<IOptions<SharplightHostingOptions>>().Value;
    }

    private static IConfiguration Json(string json) => new ConfigurationBuilder().AddJsonStream(new MemoryStream(Encoding.UTF8.GetBytes(json))).Build();

    [Fact]
    public void AJsonFileBindsThroughConfiguration_WithSizesSpansAndModels()
    {
        var options = Bind(Json("""
            {
              "reserve": "2G",
              "budget": 8589934592,
              "fitMemory": "available",
              "maxLoadedModels": 3,
              "restartExitDelay": "500ms",
              "featureToggles": { "NO_DUAL": "1" },
              "disabledFeatures": [ "paged_kv" ],
              "defaults": { "device": "0", "contextLength": 8192, "idleTimeout": "10m", "lazy": true, "experts": { "cache": "4G" }, "maxQueue": 8 },
              "models": [
                { "name": "qwen", "path": "/models/qwen.slm", "pinned": true, "lazy": false },
                { "name": "whisper", "path": "/models/whisper.slm", "kind": "task", "task": "speech-recognition", "slots": 2,
                  "auxiliary": { "vocoder": "/v.slm" } }
              ]
            }
            """));
        Assert.Equal(2 * GiB, options.ReserveBytes);
        Assert.Equal(8 * GiB, options.BudgetBytes);
        Assert.Equal(FitMemoryMode.Available, options.FitMemory);
        Assert.Equal(3, options.MaxLoadedModels);
        Assert.Equal(TimeSpan.FromMilliseconds(500), options.RestartExitDelay);
        Assert.Equal("1", options.FeatureToggles["NO_DUAL"]);
        Assert.Equal(["paged_kv"], options.DisabledFeatures);
        Assert.Equal("0", options.Defaults.Device);
        Assert.Equal(TimeSpan.FromMinutes(10), options.Defaults.IdleTimeout);
        Assert.Equal(4 * GiB, options.Defaults.Experts?.CacheBytes);
        Assert.Equal(["qwen", "whisper"], options.Models.Select(model => model.Name));
        Assert.Equal(HostedModelKind.TaskModel, options.Models[1].Kind);
        Assert.Equal("/v.slm", options.Models[1].Auxiliary!["vocoder"]);

        var qwen = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        Assert.False(qwen.Lazy);
        Assert.True(qwen.Pinned);
        Assert.Equal(8, qwen.MaxQueue);
        Assert.Equal(TimeSpan.FromMinutes(10), qwen.IdleTimeout);
        Assert.Equal(4 * GiB, qwen.Experts.CacheBytes);
        var whisper = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.True(whisper.Lazy);
        Assert.Equal(2, whisper.Slots);
    }

    [Fact]
    public void ConfigurationKeysOverrideOnlyWhatTheyName()
    {
        var configuration = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["hosting:reserve"] = "512M",
            ["hosting:defaults:slots"] = "16",
            ["hosting:models:0:name"] = "m",
            ["hosting:models:0:path"] = "/m.gguf",
            ["hosting:models:0:cpuOffload"] = "true",
            ["hosting:models:0:idleTimeout"] = "90",
        }).Build();
        var options = Bind(configuration.GetSection("hosting"), earlier =>
        {
            earlier.MaxLoadedModels = 2;
            earlier.Defaults.ContextLength = 2048;
            earlier.Defaults.Slots = 4;
        });
        Assert.Equal(512L << 20, options.ReserveBytes);
        Assert.Equal(2, options.MaxLoadedModels);
        Assert.Equal(2048, options.Defaults.ContextLength);
        Assert.Equal(16, options.Defaults.Slots);
        var model = Assert.Single(options.Models);
        Assert.True(model.CpuOffload);
        Assert.Equal(TimeSpan.FromSeconds(90), model.IdleTimeout);
    }

    [Theory]
    [InlineData("""{ "lazy": true }""")]
    [InlineData("""{ "loadStartupModels": false }""")]
    [InlineData("""{ "idleTimeoutSeconds": 60 }""")]
    [InlineData("""{ "restartExitDelaySeconds": 1 }""")]
    [InlineData("""{ "models": [ { "name": "m", "path": "/m", "expertCacheGiB": 4 } ] }""")]
    [InlineData("""{ "defaults": { "experts": { "cacheGiB": 4 } } }""")]
    [InlineData("""{ "defaults": { "contextLenght": 4096 } }""")]
    public void RemovedOrMisspelledKeysAreErrors(string json)
    {
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse(json));
        Assert.Throws<FormatException>(() => Bind(Json(json)));
    }

    [Fact]
    public void FitMemoryOfAFileIsCopied()
    {
        // #1087: CopyTo missed FitMemory, so "fitMemory" in a hosting file was ignored.
        var file = ModelHostingJson.Parse("""{ "fitMemory": "available", "reserve": "3G" }""");
        var target = new SharplightHostingOptions { Log = _ => { } };
        ModelHostingJson.CopyTo(file, target);
        Assert.Equal(FitMemoryMode.Available, target.FitMemory);
        Assert.Equal(3 * GiB, target.ReserveBytes);
        Assert.NotNull(target.Log);

        using var services = TestServices.Create(new FakeLoaderFactory(new FakePool("gpu:0", 10 * GiB)), _ => { });
        var bound = Bind(Json("""{ "fitMemory": "available" }"""));
        Assert.Equal(FitMemoryMode.Available, bound.FitMemory);
    }

    [Theory]
    [InlineData("300", 300.0)]
    [InlineData("1.5", 1.5)]
    [InlineData("500ms", 0.5)]
    [InlineData("90s", 90.0)]
    [InlineData("10m", 600.0)]
    [InlineData("2h", 7200.0)]
    [InlineData("1d", 86400.0)]
    [InlineData("00:10:00", 600.0)]
    public void SpansAreSecondsOrUnits(string text, double seconds)
    {
        Assert.Equal(TimeSpan.FromSeconds(seconds), Duration.Parse(text));
        Assert.Equal(TimeSpan.FromSeconds(seconds), ModelHostingJson.Parse($$"""{ "defaults": { "idleTimeout": "{{text}}" } }""").Defaults.IdleTimeout);
    }

    [Fact]
    public void SpansAndSizesRoundTripAsNumbers()
    {
        var options = new SharplightHostingOptions { RestartExitDelay = TimeSpan.FromSeconds(2), ReserveBytes = GiB };
        options.Defaults.IdleTimeout = TimeSpan.FromMinutes(5);
        options.Defaults.Experts = new HostedExpertOptions { CacheBytes = 4 * GiB };
        var json = ModelHostingJson.Serialize(options);
        Assert.Contains("\"idleTimeout\": 300", json, StringComparison.Ordinal);
        Assert.Contains("\"cache\": 4294967296", json, StringComparison.Ordinal);
        Assert.Contains("\"reserve\": 1073741824", json, StringComparison.Ordinal);
        var again = ModelHostingJson.Parse(json);
        Assert.Equal(TimeSpan.FromSeconds(2), again.RestartExitDelay);
        Assert.Equal(TimeSpan.FromMinutes(5), again.Defaults.IdleTimeout);
        Assert.Equal(4 * GiB, again.Defaults.Experts?.CacheBytes);
        Assert.Equal(GiB, again.ReserveBytes);
        // Unset (#1333): not written, and read back as unset (each device's own reserve).
        var unset = ModelHostingJson.Serialize(new SharplightHostingOptions());
        Assert.DoesNotContain("\"reserve\"", unset, StringComparison.Ordinal);
        Assert.Null(ModelHostingJson.Parse(unset).ReserveBytes);
    }

    [Fact]
    public void EveryTuningKeyIsSettablePerModelAndAsADefault()
    {
        // One shape: a model entry has every key of the defaults (it derives from them), and every key resolves from either place.
        Assert.True(typeof(HostedModelTuning).IsAssignableFrom(typeof(HostedModelOptions)));
        var defaults = new HostedModelTuning
        {
            Device = "cpu", ContextLength = 1024, BatchTokens = 64, MaxSequenceLength = 2048, Slots = 3, KvCacheTokens = 4096, KvCacheType = "q8_0",
            Projector = "/p", ImageTokens = 2560, DefaultImageTokens = 1024, ChatTemplate = "/t", ResponseFormatHint = false, Lazy = true, Pinned = true, CpuOffload = true,
            Experts = new HostedExpertOptions { OnDisk = true, CacheBytes = GiB, ReadDepth = 4, PredictionLayers = 2 }, MatrixPrecision = MatrixPrecision.Fast, BatchInvariant = true,
            Performance = new HostedPerformanceOptions { Bf16ResidualStream = false, FusedAttentionGate = true, F16RerankerAttention = false },
            PackageGraphs = PackageGraphs.Stored, AudioFeatureExtraction = Tasks.AudioFeatureExtraction.Graph, WarmUp = false, OwnVoice = false, SpokenFirstAudioHold = TimeSpan.FromMilliseconds(250), IdleTimeout = TimeSpan.FromMinutes(1), MaxQueue = 5,
        };
        foreach (var property in typeof(HostedModelTuning).GetProperties())
        {
            Assert.True(property.GetValue(defaults) is not null, $"{property.Name} is not set in this test");
        }

        var fromDefaults = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m" }, defaults);
        var model = new HostedModelOptions { Name = "m", Path = "/m" };
        foreach (var property in typeof(HostedModelTuning).GetProperties())
        {
            property.SetValue(model, property.GetValue(defaults));
        }

        var fromModel = HostedModelSettings.Resolve(model);
        // Experts merge member by member (HostedExpertOptions.Resolve) into the engine's ExpertOptions.
        Assert.All(new[] { fromDefaults.Experts, fromModel.Experts }, experts =>
            Assert.Equal((true, GiB, 4, 2), (experts.OnDisk, experts.CacheBytes, experts.ReadDepth, experts.PredictionLayers)));
        // Performance overrides merge member by member (HostedPerformanceOptions.Resolve) into the engine's PerformanceOptions.
        Assert.All(new[] { fromDefaults.Performance, fromModel.Performance }, performance =>
            Assert.Equal(new PerformanceOptions { Bf16ResidualStream = false, FusedAttentionGate = true, F16RerankerAttention = false }, performance));
        foreach (var property in typeof(HostedModelTuning).GetProperties()
            .Where(p => p.Name is not (nameof(HostedModelTuning.Experts) or nameof(HostedModelTuning.Performance))))
        {
            var resolved = typeof(HostedModelSettings).GetProperty(property.Name)
                ?? throw new InvalidOperationException($"HostedModelSettings has no {property.Name}");
            Assert.Equal(property.GetValue(defaults), resolved.GetValue(fromDefaults));
            Assert.Equal(property.GetValue(defaults), resolved.GetValue(fromModel));
        }
    }

    /// <summary>#1966: the <c>performance</c> object binds from configuration as from the hosting JSON; a misspelled member is an error.</summary>
    [Fact]
    public void PerformanceOverridesBindFromConfiguration()
    {
        var bound = Bind(Json("""{ "defaults": { "performance": { "bf16ResidualStream": false, "bf16GatedActivations": true, "f16RerankerAttention": false } } }"""));
        Assert.False(bound.Defaults.Performance!.Bf16ResidualStream);
        Assert.True(bound.Defaults.Performance!.Bf16GatedActivations);
        Assert.Null(bound.Defaults.Performance!.FusedAttentionGate);
        Assert.False(bound.Defaults.Performance!.F16RerankerAttention);
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse("""{ "defaults": { "performance": { "bf16Residual": false } } }"""));
    }

    [Fact]
    public void SlotsDefaultToOneAndConcurrentRequestsFollowTheSetting()
    {
        var chat = HostedModelSettings.Resolve(new HostedModelOptions { Name = "c", Path = "/c" });
        Assert.Equal(1, chat.Slots);
        Assert.Null(chat.ConcurrentRequests);
        Assert.Equal(6, HostedModelSettings.Resolve(new HostedModelOptions { Name = "c", Path = "/c" }, new HostedModelTuning { Slots = 6 }).ConcurrentRequests);
        Assert.Equal(1, HostedModelSettings.Resolve(new HostedModelOptions { Name = "s", Path = "/s", Kind = HostedModelKind.TaskModel, Task = ModelKinds.SpeechToSpeech }).Slots);
        Assert.Equal(6, HostedModelSettings.Resolve(new HostedModelOptions { Name = "s", Path = "/s", Kind = HostedModelKind.TaskModel }, new HostedModelTuning { Slots = 6 }).Slots);
    }

    [Fact]
    public void AZeroIdleTimeoutIsNever()
    {
        var model = new HostedModelOptions { Name = "m", Path = "/m", IdleTimeout = TimeSpan.Zero };
        Assert.Null(HostedModelSettings.Resolve(model, new HostedModelTuning { IdleTimeout = TimeSpan.FromMinutes(5) }).IdleTimeout);
    }
}
