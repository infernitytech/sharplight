using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// A chat model's own voice (#1187): the speech models <see cref="IModelImporter.FindPairedModels"/> reports are sized from their files and added to the
/// model's primary-device requirement, <see cref="ChatModelOptions.OwnVoice"/> (hosting <c>ownVoice</c>) turns them off without looking for them, and
/// their device at first use is the primary one, or the fallback when the primary has no room left.
/// </summary>
public sealed class OwnVoiceHostingTests : IDisposable
{
    private const long GiB = 1L << 30;
    private static readonly DeviceInfo s_gpu = new() { Provider = "vulkan", Index = 0, Name = "GPU 0", Kind = DeviceKind.DiscreteGpu };
    private static readonly DeviceInfo s_cpu = new() { Provider = "cpu", Index = 0, Name = "CPU", Kind = DeviceKind.Cpu };

    private readonly string _directory = Directory.CreateTempSubdirectory("sharplight-own-voice-").FullName;
    private readonly ServiceProvider _services;
    private readonly string _chat;
    private readonly string _generator;
    private readonly string _decoder;
    private readonly PairedGgufImporter _importer;
    private readonly ModelLoader _loader;

    public OwnVoiceHostingTests()
    {
        var bytes = HeaderPlanFitTests.TinyLlama();
        _chat = Write("chat.gguf", bytes);
        _generator = Write("tts.gguf", bytes);
        _decoder = Write("token2wav.gguf", bytes);
        var services = new ServiceCollection();
        services.AddSharplight();
        _services = services.BuildServiceProvider();
        var loader = _services.GetRequiredService<ModelLoader>();
        _importer = new PairedGgufImporter(_chat, _generator, _decoder);
        _loader = new ModelLoader(new ModelImporterCatalog([_importer, .. loader.Importers.Importers]), loader.Architectures);
    }

    public void Dispose()
    {
        _services.Dispose();
        Directory.Delete(_directory, recursive: true);
    }

    private string Write(string name, byte[] bytes)
    {
        string path = Path.Combine(_directory, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static FakeMemoryDevice Gpu(long free) => new(s_gpu, new DeviceMemoryInfo(16 * GiB, free, 0, 0, true));

    private LlmChatModelLoader Loader(IComputeDevice device, bool ownVoice, DeviceSlot? fallback = null) =>
        new(_loader, "chat", _chat, new LlmLoadOptions { Devices = [new DeviceSlot { Device = device }], Fallback = fallback, ContextLength = 256 },
            new ChatModelOptions { MaxConcurrentRequests = 2, OwnVoice = ownVoice });

    /// <summary>The weight bytes of the tiny GGUF, as its header lists them.</summary>
    private long WeightBytes()
    {
        var source = _importer.OpenHeader(_chat);
        try
        {
            return source.Weights.Values.Sum(w => w.ByteSize);
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    [Fact]
    public void TheSpeechModelsAreSizedFromTheirFiles()
    {
        var voice = LlmChatModelLoader.EstimateOwnVoiceFootprint(_loader, _chat, new ChatModelOptions());

        long weights = 2 * WeightBytes();
        Assert.Equal(weights, voice.WeightBytes);
        Assert.Equal(0, voice.StateBytes);
        Assert.Equal((long)(weights * 0.25) + (512L << 20), voice.ActivationBytes);
        Assert.Equal(1, _importer.PairedLookups);
    }

    [Fact]
    public void OffTheSpeechModelsAreNotLookedFor()
    {
        Assert.Equal(default, LlmChatModelLoader.EstimateOwnVoiceFootprint(_loader, _chat, new ChatModelOptions { OwnVoice = false }));
        // A speech output of the service's own takes precedence too.
        Assert.Equal(default, LlmChatModelLoader.EstimateOwnVoiceFootprint(_loader, _chat,
            new ChatModelOptions { Service = { SpeechOutput = new SilentChatSpeechOutput() } }));
        Assert.Equal(0, _importer.PairedLookups);

        using var prepared = Loader(Gpu(8 * GiB), ownVoice: false).Prepare(TestContext.Current.CancellationToken);
        Assert.Equal(0, _importer.PairedLookups);
    }

    [Fact]
    public void ThePrimaryRequirementIncludesTheSpeechModels()
    {
        var device = Gpu(8 * GiB);
        using var without = Loader(device, ownVoice: false).Prepare(TestContext.Current.CancellationToken);
        using var with = Loader(device, ownVoice: true).Prepare(TestContext.Current.CancellationToken);

        long voice = LlmChatModelLoader.EstimateOwnVoiceFootprint(_loader, _chat, new ChatModelOptions()).Total;
        Assert.True(voice > 512L << 20);
        Assert.Single(with.Requirements);
        Assert.Equal(without.Requirements[0].Bytes + voice, with.Requirements[0].Bytes);
        Assert.Equal(without.Requirements[0].Domain.Id, with.Requirements[0].Domain.Id);
        // A shrinkable default cache keeps the speech models' room too.
        if (without.ShrinkableTo is { } least)
        {
            Assert.Equal(least + voice, with.ShrinkableTo);
        }
    }

    [Fact]
    public async Task TheHostRefusesAModelWhoseVoiceDoesNotFit()
    {
        var device = Gpu(8 * GiB);
        long chatOnly, placementReserve;
        using (var prepared = Loader(device, ownVoice: false).Prepare(TestContext.Current.CancellationToken))
        {
            chatOnly = prepared.Requirements[0].Bytes;
            placementReserve = prepared.PlacementReserveBytes;
        }

        // Room for the chat model alone (with the reserve its compilations keep free, #2414), not for its voice.
        Assert.True(placementReserve > 0);
        var small = Gpu(chatOnly + placementReserve + (64L << 20));
        using var host = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        host.Register(new ModelRegistration { Name = "chat", Loader = Loader(small, ownVoice: true) });
        await Assert.ThrowsAsync<ModelDoesNotFitException>(() => host.LoadAsync("chat", TestContext.Current.CancellationToken));

        // Off, the same room admits it (the fake device then fails to compile, which is not an admission failure).
        using var other = new ModelHost(new ModelHostOptions { ReserveBytes = 0 });
        other.Register(new ModelRegistration { Name = "chat", Loader = Loader(small, ownVoice: false) });
        var error = await Record.ExceptionAsync(() => other.LoadAsync("chat", TestContext.Current.CancellationToken));
        Assert.IsNotType<ModelDoesNotFitException>(error);
    }

    [Fact]
    public void TheVoiceLoadsOnTheFallbackWhenThePrimaryHasNoRoomLeft()
    {
        var speech = ChatSpeechModels.Find(_loader.Importers, _chat, new ChatModelOptions())!;
        long needed = speech.Footprint.Total;
        var roomy = new DeviceSlot { Device = Gpu(needed) };
        var full = new DeviceSlot { Device = Gpu(needed - 1) };
        var cpu = new DeviceSlot { Device = new FakeMemoryDevice(s_cpu, new DeviceMemoryInfo(64 * GiB, 64 * GiB, 0, 0, true)) };
        var log = new List<string>();

        Assert.Same(roomy, speech.PickDevice([roomy], cpu, log.Add));
        Assert.Empty(log);
        Assert.Same(cpu, speech.PickDevice([full], cpu, log.Add));
        Assert.Contains("CPU", Assert.Single(log), StringComparison.Ordinal);
        // Without a fallback the primary device is still tried.
        Assert.Same(full, speech.PickDevice([full], null, log.Add));
        Assert.Null(speech.PickDevice([], null, log.Add));
    }

    [Fact]
    public void HostingJsonReadsMergesAndPassesOwnVoice()
    {
        var options = ModelHostingJson.Parse("""
            {
              "defaults": { "ownVoice": false },
              "models": [
                { "name": "a", "path": "/a.gguf" },
                { "name": "b", "path": "/b.gguf", "ownVoice": true }
              ]
            }
            """);
        Assert.True(HostedModelSettings.Resolve(new HostedModelOptions { Name = "m", Path = "/m.gguf" }, new HostedModelTuning()).OwnVoice);
        var a = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var b = HostedModelSettings.Resolve(options.Models[1], options.Defaults);
        Assert.False(a.OwnVoice);
        Assert.True(b.OwnVoice);

        var again = ModelHostingJson.Parse(ModelHostingJson.Serialize(options));
        Assert.False(again.Defaults.OwnVoice);
        Assert.Null(again.Models[0].OwnVoice);
        Assert.True(again.Models[1].OwnVoice);

        Assert.False(ChatOptions(a).OwnVoice);
        Assert.True(ChatOptions(b).OwnVoice);
    }

    private ChatModelOptions ChatOptions(HostedModelSettings settings)
        => ChatModelLoaderFactory.CreateChatOptions(new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, _services));
}
