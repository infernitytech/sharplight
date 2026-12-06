using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving;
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

    [Fact]
    public void MaxInterTokenLatencyRoundTripsAndReachesTheEngine()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.MaxInterTokenLatency);
        Assert.Null(EngineOf(unset).MaxInterTokenLatency);

        var options = ModelHostingJson.Parse("""{ "defaults": { "maxInterTokenLatency": "20ms" }, "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "maxInterTokenLatency": "30ms" } ] }""");
        Assert.Equal(TimeSpan.FromMilliseconds(20), options.Defaults.MaxInterTokenLatency);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        Assert.Equal(TimeSpan.FromMilliseconds(20), a.MaxInterTokenLatency);
        Assert.Equal(TimeSpan.FromMilliseconds(20), EngineOf(a).MaxInterTokenLatency);
        Assert.Equal(TimeSpan.FromMilliseconds(30), EngineOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults)).MaxInterTokenLatency);
        Assert.Equal(TimeSpan.FromMilliseconds(20), ModelHostingJson.Parse(ModelHostingJson.Serialize(options)).Defaults.MaxInterTokenLatency);

        var off = ModelHostingJson.Parse("""{ "defaults": { "maxInterTokenLatency": 0 }, "models": [ { "name": "a", "path": "/a.slm" } ] }""");
        Assert.Null(EngineOf(HostedModelSettings.Resolve(off.Models[0], off.Defaults)).MaxInterTokenLatency);
    }

    [Fact]
    public void MaxWaveHoldRoundTripsAndReachesTheEngine()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.MaxWaveHold);
        Assert.Null(EngineOf(unset).MaxWaveHold);

        var options = ModelHostingJson.Parse("""{ "defaults": { "maxWaveHold": "10s" }, "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "maxWaveHold": 0 } ] }""");
        Assert.Equal(TimeSpan.FromSeconds(10), options.Defaults.MaxWaveHold);
        Assert.Equal(TimeSpan.FromSeconds(10), EngineOf(HostedModelSettings.Resolve(options.Models[0], options.Defaults)).MaxWaveHold);
        Assert.Null(EngineOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults)).MaxWaveHold);
        Assert.Equal(TimeSpan.FromSeconds(10), ModelHostingJson.Parse(ModelHostingJson.Serialize(options)).Defaults.MaxWaveHold);
    }

    [Fact]
    public void MaxStepStretchRoundTripsAndReachesTheEngine()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.MaxStepStretch);
        Assert.Equal(new Sharplight.Llm.Serving.EngineOptions().MaxStepStretch, EngineOf(unset).MaxStepStretch);

        var options = ModelHostingJson.Parse("""{ "defaults": { "maxStepStretch": 3 }, "models": [ { "name": "a", "path": "/a.slm" }, { "name": "b", "path": "/b.slm", "maxStepStretch": 0 } ] }""");
        Assert.Equal(3, options.Defaults.MaxStepStretch);
        Assert.Equal(3, EngineOf(HostedModelSettings.Resolve(options.Models[0], options.Defaults)).MaxStepStretch);
        Assert.Equal(0, EngineOf(HostedModelSettings.Resolve(options.Models[1], options.Defaults)).MaxStepStretch);
        Assert.Equal(3, ModelHostingJson.Parse(ModelHostingJson.Serialize(options)).Defaults.MaxStepStretch);
    }

    [Fact]
    public void KvAdmissionRoundTripsAndReachesTheEngine()
    {
        var unset = HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.slm" }, new HostedModelTuning());
        Assert.Null(unset.KvAdmission);
        Assert.Equal(KvAdmissionPolicy.Queue, EngineOf(unset).KvAdmission);

        var options = ModelHostingJson.Parse("""{ "defaults": { "kvAdmission": "preempt" }, "models": [ { "name": "a", "path": "/a.slm" } ] }""");
        Assert.Equal(KvAdmissionPolicy.Preempt, options.Defaults.KvAdmission);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        Assert.Equal(KvAdmissionPolicy.Preempt, a.KvAdmission);
        Assert.Equal(KvAdmissionPolicy.Preempt, EngineOf(a).KvAdmission);
        Assert.Equal(KvAdmissionPolicy.Preempt, ModelHostingJson.Parse(ModelHostingJson.Serialize(options)).Defaults.KvAdmission);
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

    private static Sharplight.Llm.Serving.Chat.ModelServiceOptions ServiceOf(HostedModelSettings settings)
    {
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, new ServiceCollection().BuildServiceProvider());
        return ChatModelLoaderFactory.CreateChatOptions(context).Service;
    }

    private static EngineOptions EngineOf(HostedModelSettings settings)
    {
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, new ServiceCollection().BuildServiceProvider());
        return ChatModelLoaderFactory.CreateChatOptions(context).Engine;
    }
}
