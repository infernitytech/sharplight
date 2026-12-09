using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Hosting;

namespace Sharplight.Hosting.Tests;

/// <summary>The JSON form of the hosting options.</summary>
public sealed class ModelHostingJsonTests
{
    private const string Json = """
        {
          // comments and trailing commas are fine
          "reserve": "2G",
          "budget": 8589934592,
          "maxLoadedModels": 3,
          "featureToggles": { "NO_DUAL": "1", "SHARPLIGHT_CPU_INT_GEMM": "0" },
          "defaults": { "device": "vulkan:1", "contextLength": 8192, "slots": 8, "cpuOffload": true, "idleTimeout": 600, "lazy": true },
          "models": [
            { "name": "qwen", "path": "/models/qwen.slm", "device": 0, "pinned": true, "lazy": false },
            { "name": "bge", "path": "/models/bge.slm", "kind": "Embedding" },
            { "name": "rerank", "path": "/models/rerank.slm", "kind": "reranker", "device": "cpu" },
            { "name": "whisper", "path": "/models/whisper.slm", "kind": "task", "task": "speech-recognition", },
          ],
        }
        """;

    [Fact]
    public void ParsesSizesKindsAndDevices()
    {
        var options = ModelHostingJson.Parse(Json);
        Assert.Equal(2L << 30, options.ReserveBytes);
        Assert.Equal(8L << 30, options.BudgetBytes);
        Assert.Equal(3, options.MaxLoadedModels);
        Assert.Equal(TimeSpan.FromMinutes(10), options.Defaults.IdleTimeout);
        Assert.True(options.Defaults.Lazy);
        Assert.Equal("1", options.FeatureToggles["NO_DUAL"]);
        Assert.Equal("0", options.FeatureToggles["SHARPLIGHT_CPU_INT_GEMM"]);
        Assert.Equal(8192, options.Defaults.ContextLength);
        Assert.Equal(["qwen", "bge", "rerank", "whisper"], options.Models.Select(model => model.Name));
        Assert.Equal("0", options.Models[0].Device);
        Assert.Equal(HostedModelKind.Embedding, options.Models[1].Kind);
        Assert.Equal(HostedModelKind.Reranker, options.Models[2].Kind);
        Assert.Equal(HostedModelKind.TaskModel, options.Models[3].Kind);
        Assert.Equal("speech-recognition", options.Models[3].Task);
    }

    [Fact]
    public void SettingsFallBackToTheDefaults()
    {
        var options = ModelHostingJson.Parse(Json);
        var qwen = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var bge = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.Equal("0", qwen.Device);
        Assert.False(qwen.Lazy);
        Assert.True(qwen.Pinned);
        Assert.Equal(8, qwen.Slots);
        Assert.Equal("vulkan:1", bge.Device);
        Assert.True(bge.Lazy);
        Assert.True(bge.CpuOffload);
        Assert.Equal(8192, bge.ContextLength);
        Assert.Equal("/models/bge.slm", bge.Description);
    }

    [Fact]
    public void RoundTrips()
    {
        var options = ModelHostingJson.Parse(Json);
        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(options.ReserveBytes, again.ReserveBytes);
        Assert.Equal(options.Models.Select(model => (model.Name, model.Kind, model.Device)), again.Models.Select(model => (model.Name, model.Kind, model.Device)));
    }

    [Theory]
    [InlineData("{ \"reserve\": \"lots\" }")]
    [InlineData("{ \"models\": [ { \"name\": \"x\", \"kind\": \"juggler\" } ] }")]
    [InlineData("null")]
    public void RejectsInvalidFiles(string json)
    {
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse(json));
    }

    [Theory]
    [InlineData("1024", 1024L)]
    [InlineData("512M", 512L << 20)]
    [InlineData("1.5G", 3L << 29)]
    [InlineData("2GiB", 2L << 30)]
    [InlineData("2gb", 2L << 30)]
    public void ParsesMemorySizes(string text, long bytes)
    {
        Assert.Equal(bytes, MemorySize.Parse(text));
    }

    [Fact]
    public void DeviceSpecificationsSplit()
    {
        Assert.Equal(["auto"], DeviceSpecifications.Split(null));
        Assert.Equal(["0", "vulkan:1"], DeviceSpecifications.Split(" 0, vulkan:1 "));
        Assert.True(DeviceSpecifications.IsCpu("CPU"));
        Assert.False(DeviceSpecifications.IsCpu("cpu,0"));
    }

    [Fact]
    public void DisabledFeaturesRoundTrip()
    {
        var defaults = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Empty(defaults.DisabledFeatures);

        var options = ModelHostingJson.Parse("""
            {
              "models": [
                { "name": "a", "path": "/a.slm" },
                { "name": "b", "path": "/b.slm", "disabledFeatures": ["block_scaled_fp8"] },
              ],
            }
            """);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.Empty(a.DisabledFeatures);
        Assert.Equal([Sharplight.Runtime.DeviceFeatures.BlockScaledFp8], b.DisabledFeatures);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal([Sharplight.Runtime.DeviceFeatures.BlockScaledFp8], again.Models[1].DisabledFeatures);
        Assert.Null(again.Models[0].DisabledFeatures);
    }

    [Theory]
    [InlineData("microBatches")]
    [InlineData("prefillChunk")]
    [InlineData("prefixCache")]
    [InlineData("kvStateSnapshots")]
    [InlineData("kvWindowSlots")]
    [InlineData("stepTokens")]
    [InlineData("minStepTokens")]
    [InlineData("maxInterTokenLatency")]
    [InlineData("maxStepStretch")]
    [InlineData("maxWaveHold")]
    [InlineData("kvAdmission")]
    [InlineData("speculationMaxBatch")]
    [InlineData("ngramDraftTokens")]
    [InlineData("mtpDraftTokens")]
    [InlineData("draftMinConfidence")]
    public void BatchingKeysMovedToSharplightServerAreRejected(string key)
    {
        // Open-core split (#1946): the batching engine's tuning and speculative decoding are Sharplight Server's (#1947), so the open host's JSON no longer knows these keys.
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse($$"""{ "defaults": { "{{key}}": 1 }, "models": [ { "name": "a", "path": "/a.slm" } ] }"""));
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse($$"""{ "models": [ { "name": "a", "path": "/a.slm", "{{key}}": 1 } ] }"""));
    }

    [Fact]
    public void ResponseFormatHintRoundTripsAndReachesTheService()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.ResponseFormatHint);
        Assert.True(ServiceOf(unset).ResponseFormatHint);

        var options = ModelHostingJson.Parse("""
            { "defaults": { "responseFormatHint": false },
              "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "responseFormatHint": true } ] }
            """);
        Assert.False(ServiceOf(HostedModelSettings.Resolve(options.Models[0], options.Defaults)).ResponseFormatHint);
        Assert.True(ServiceOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults)).ResponseFormatHint);
        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.False(again.Defaults.ResponseFormatHint);
        Assert.True(again.Models[1].ResponseFormatHint);
    }

    /// <summary>#1978: <c>spokenFirstAudioHold</c> (seconds or a span) per model over the defaults, round-trips and reaches <see cref="Sharplight.Llm.Serving.Chat.ModelServiceOptions.SpokenFirstAudioHold"/>.</summary>
    [Fact]
    public void SpokenFirstAudioHoldParsesRoundTripsAndReachesTheService()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.SpokenFirstAudioHold);
        Assert.Null(ServiceOf(unset).SpokenFirstAudioHold);

        var options = ModelHostingJson.Parse("""
            { "defaults": { "spokenFirstAudioHold": "500ms" },
              "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "spokenFirstAudioHold": 2 },
                          { "name": "c", "path": "/c.slm", "spokenFirstAudioHold": 0 } ] }
            """);
        Assert.Equal(TimeSpan.FromMilliseconds(500), options.Defaults.SpokenFirstAudioHold);
        Assert.Equal(TimeSpan.FromMilliseconds(500), ServiceOf(HostedModelSettings.Resolve(options.Models[0], options.Defaults)).SpokenFirstAudioHold);
        Assert.Equal(TimeSpan.FromSeconds(2), ServiceOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults)).SpokenFirstAudioHold);
        // Zero is kept (never holds), not taken as unset.
        Assert.Equal(TimeSpan.Zero, ServiceOf(HostedModelSettings.Resolve(options.Models[2], options.Defaults)).SpokenFirstAudioHold);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal(TimeSpan.FromMilliseconds(500), again.Defaults.SpokenFirstAudioHold);
        Assert.Null(again.Models[0].SpokenFirstAudioHold);
        Assert.Equal(TimeSpan.FromSeconds(2), again.Models[1].SpokenFirstAudioHold);
        Assert.Throws<FormatException>(() => ModelHostingJson.Parse("""{ "defaults": { "spokenFirstAudioHold": "soon" } }"""));
    }

    /// <summary>
    /// #2383: <c>imageTokens</c> (the compiled bound, <see cref="Sharplight.Llm.LlmLoadOptions.ImageTokens"/>) and <c>defaultImageTokens</c> (the budget of
    /// auto-detail chat images, <see cref="Sharplight.Llm.Serving.Chat.ModelServiceOptions.DefaultImageTokens"/>) per model over the defaults, round-trip,
    /// reach the load and chat options, and refuse budgets that are not positive.
    /// </summary>
    [Fact]
    public void ImageTokenBudgetsRoundTripAndReachTheLoadAndTheService()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.ImageTokens);
        Assert.Null(unset.DefaultImageTokens);
        Assert.Null(LoadOf(unset).ImageTokens);
        Assert.Null(ServiceOf(unset).DefaultImageTokens);

        var options = ModelHostingJson.Parse("""
            { "defaults": { "imageTokens": 2560, "defaultImageTokens": 1024 },
              "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "imageTokens": 4096, "defaultImageTokens": 512 } ] }
            """);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.Equal(new Sharplight.Vision.ImageTokenLimits(null, 2560), LoadOf(a).ImageTokens);
        Assert.Equal(1024, ServiceOf(a).DefaultImageTokens);
        Assert.Equal(new Sharplight.Vision.ImageTokenLimits(null, 4096), LoadOf(b).ImageTokens);
        Assert.Equal(512, ServiceOf(b).DefaultImageTokens);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.Equal((2560, 1024), (again.Defaults.ImageTokens, again.Defaults.DefaultImageTokens));
        Assert.Null(again.Models[0].ImageTokens);
        Assert.Equal((4096, 512), (again.Models[1].ImageTokens, again.Models[1].DefaultImageTokens));

        Assert.Throws<ArgumentException>(() => HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm", ImageTokens = 0 }));
        Assert.Throws<ArgumentException>(() => HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" },
            new HostedModelTuning { DefaultImageTokens = -1 }));
    }

    /// <summary>
    /// #2707: <c>maxSequenceLength</c> (an embedder's or reranker's longest input) per model over the defaults reaches the task load options; unset leaves the
    /// model's maximum (0), and the encoder defaults' batch tokens stay; values that are not positive are refused.
    /// </summary>
    [Fact]
    public void MaxSequenceLengthReachesTheTaskLoad()
    {
        var options = ModelHostingJson.Parse("""
            { "defaults": { "maxSequenceLength": 8192 },
              "models": [ { "name": "a", "path": "/a.slm", "kind": "embedding" }, { "name": "b", "path": "/b.slm", "kind": "reranker", "maxSequenceLength": 2048 } ] }
            """);
        var a = TaskLoadOf(HostedModelSettings.Resolve(options.Models[0], options.Defaults), Sharplight.Models.ModelKinds.TextEmbedding);
        var b = TaskLoadOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults), Sharplight.Models.ModelKinds.TextReranking);
        Assert.Equal((8192, 8192), (a.MaxSequenceLength, a.MaxBatchTokens));
        Assert.Equal(2048, b.MaxSequenceLength);
        var unset = TaskLoadOf(HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm", Kind = HostedModelKind.Embedding }), Sharplight.Models.ModelKinds.TextEmbedding);
        Assert.Equal(0, unset.MaxSequenceLength);
        Assert.Equal(2048, ModelHostingJson.Parse(ModelHostingJson.Serialize(options)).Models[1].MaxSequenceLength);
        Assert.Throws<ArgumentException>(() => HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm", MaxSequenceLength = 0 }));
    }

    private static Sharplight.Tasks.TaskLoadOptions TaskLoadOf(HostedModelSettings settings, string kind)
    {
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, new ServiceCollection().BuildServiceProvider());
        return TaskModelLoaderFactory.CreateLoadOptions(context, kind, new DevicePlacement([], null));
    }

    private static Sharplight.Llm.LlmLoadOptions LoadOf(HostedModelSettings settings)
    {
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, new ServiceCollection().BuildServiceProvider());
        return ChatModelLoaderFactory.CreateLoadOptions(context, new DevicePlacement([], null));
    }

    private static Sharplight.Llm.Serving.Chat.ModelServiceOptions ServiceOf(HostedModelSettings settings)
    {
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, new ServiceCollection().BuildServiceProvider());
        return ChatModelLoaderFactory.CreateChatOptions(context).Service;
    }
}
