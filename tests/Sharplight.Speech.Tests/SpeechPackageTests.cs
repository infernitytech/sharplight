using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Speech-recognition models in <c>.slm</c> packages: conversion stores the description (kind and components) and the attachments,
/// the package loads through the task layer and transcribes exactly like its source, and precompilation covers both component graphs.
/// </summary>
public sealed class SpeechPackageTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "sharplight-speech-" + Guid.NewGuid().ToString("N"));

    /// <summary>Creates the scratch directory.</summary>
    public SpeechPackageTests() => Directory.CreateDirectory(_directory);

    /// <summary>A converted package describes the model and transcribes like the source.</summary>
    [Theory]
    [InlineData("whisper.cpp", "ggml-tiny.en-q5_1", "cpu")]
    [InlineData("whisper.cpp", "ggml-tiny", "vulkan")]
    [InlineData("hf", "whisper-tiny.en", "cpu")]
    public async Task PackageTranscribesLikeItsSource(string format, string name, string device)
    {
        string source = format == "hf" ? SpeechEnvironment.HuggingFace(name) : SpeechEnvironment.WhisperCpp(name);
        if (!SpeechEnvironment.Available(source, device))
        {
            Assert.Skip($"{source}, jfk.wav or the {device} device is missing.");
        }

        string package = Path.Combine(_directory, name + ".slm");
        TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);

        var info = ModelPackage.Inspect(package);
        Assert.True(info.Definition.HasDescription);
        var description = info.Definition.Description;
        Assert.Equal(ModelKinds.SpeechRecognition, description.Kind);
        Assert.Equal(
            [ModelComponentRoles.Encoder, ModelComponentRoles.Decoder, ModelComponentRoles.Tokenizer, ModelComponentRoles.FeatureExtractor],
            description.Components.Select(c => c.Role));
        Assert.Contains(info.Attachments, a => a.Name == "feature-extractor/mel-filters");
        Assert.Contains(info.Attachments, a => a.Name == "tokenizer/tokenizer.json");

        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var options = new SpeechRecognitionOptions { Language = name.Contains(".en", StringComparison.Ordinal) ? null : "en" };
        var expected = await Transcribe(source, device, audio, options);
        var actual = await Transcribe(package, device, audio, options);
        Assert.Equal(expected.Text, actual.Text);
        Assert.Equal(expected.Segments.SelectMany(s => s.Tokens), actual.Segments.SelectMany(s => s.Tokens));
    }

    /// <summary>The other speech families convert to packages that transcribe like their sources (raw-waveform, CTC and transducer models, streaming FastConformer and causal audio language models).</summary>
    [Theory]
    [InlineData("moonshine-tiny", "cpu")]
    [InlineData("parakeet-ctc-0.6b", "vulkan")]
    [InlineData("parakeet-tdt-0.6b-v3", "vulkan")]
    [InlineData("nemotron-3.5-asr-streaming-0.6b", "cpu")]
    [InlineData("Voxtral-Mini-4B-Realtime-2602", "cpu")]
    [InlineData("GigaAM-v4", "cpu")]
    [InlineData("GigaAM-v4-ctc", "cpu")]
    [InlineData("GigaAM-Multilingual-v2", "cpu")]
    [InlineData("GigaAM-v4", "vulkan")]
    [InlineData("GigaAM-v4-ctc", "vulkan")]
    [InlineData("GigaAM-Multilingual-v2", "vulkan")]
    public async Task OtherFamiliesPackageAndTranscribeLikeTheirSources(string name, string device)
    {
        string source = SpeechEnvironment.HuggingFace(name);
        if (!SpeechEnvironment.Available(source, device))
        {
            Assert.Skip($"{source}, jfk.wav or the {device} device is missing.");
        }

        string package = Path.Combine(_directory, name + ".slm");
        TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);
        var description = ModelPackage.Inspect(package).Definition.Description;
        Assert.Equal(ModelKinds.SpeechRecognition, description.Kind);
        Assert.Contains(description.Components, c => c.Role == ModelComponentRoles.FeatureExtractor);

        var audio = WavFile.Read(SpeechEnvironment.Jfk);
        var expected = await Transcribe(source, device, audio, new SpeechRecognitionOptions());
        var actual = await Transcribe(package, device, audio, new SpeechRecognitionOptions());
        Assert.Contains("ask not what your country can do for you", actual.Text, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(expected.Text, actual.Text);
        Assert.Equal(expected.Segments.SelectMany(s => s.Tokens), actual.Segments.SelectMany(s => s.Tokens));
    }

    /// <summary>
    /// A Cohere Transcribe package keeps the waveform chunking (its metadata) and transcribes a two-chunk German recording like its source
    /// (bf16 weights stored as they are).
    /// </summary>
    [Fact]
    public async Task CohereTranscribePackageChunksLikeItsSource()
    {
        string source = SpeechEnvironment.HuggingFace("cohere-transcribe-03-2026");
        string clip = SpeechEnvironment.Audio("mls-german-4");
        if (!SpeechEnvironment.Available(source, "vulkan") || !File.Exists(clip))
        {
            Assert.Skip($"{source}, mls-german-4.wav or the GPU is missing.");
        }

        string package = Path.Combine(_directory, "cohere-transcribe.slm");
        TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);
        var definition = ModelPackage.Inspect(package).Definition;
        Assert.Equal(ModelKinds.SpeechRecognition, definition.Description.Kind);
        Assert.True(definition.Metadata.ContainsKey(SpeechKeys.ChunkSeconds));

        var audio = WavFile.Read(clip);
        var options = new SpeechRecognitionOptions { Language = "de" };
        var expected = await Transcribe(source, "vulkan", audio, options);
        var actual = await Transcribe(package, "vulkan", audio, options);
        Assert.Equal(2, actual.Segments.Count);
        Assert.Equal(expected.Text, actual.Text);
        Assert.Equal(expected.Segments.SelectMany(s => s.Tokens), actual.Segments.SelectMany(s => s.Tokens));
        Assert.Equal(expected.Segments.Select(s => s.Start), actual.Segments.Select(s => s.Start));
    }

    /// <summary>Precompiling a speech package for the GPU under test (Vulkan, or the provider SHARPLIGHT_TEST_PROVIDER names) stores the kernels of both components; a load then compiles nothing new.</summary>
    [Fact]
    public async Task PrecompiledPackageLoadsWithStoredKernels()
    {
        string source = SpeechEnvironment.WhisperCpp("ggml-tiny.en");
        if (!SpeechEnvironment.Available(source, "vulkan"))
        {
            Assert.Skip("ggml-tiny.en, jfk.wav or the GPU is missing.");
        }

        string package = Path.Combine(_directory, "tiny.en.slm");
        TestHost.Packages.Convert(source, package, cancellationToken: TestContext.Current.CancellationToken);
        var logs = new List<string>();
        // The provider under test (SHARPLIGHT_TEST_PROVIDER), not a plain VulkanProvider: on macOS Vulkan needs MoltenVK, which this project
        // does not bundle, and the load below runs on the GPU under test anyway.
        var gpu = SpeechEnvironment.Device("vulkan")!;
        var provider = TestGpu.CreateProvider();
        var device = provider.GetDevices().First(d => d.Index == gpu.Info.Index);
        await TestHost.Packages.PrecompileAsync(package, [PrecompileTarget.Device(provider, device)], new PrecompileOptions(), new MessageLog(logs),
            TestContext.Current.CancellationToken);
        Assert.Contains(logs, l => l.Contains("Component 'encoder'", StringComparison.Ordinal));
        Assert.Contains(logs, l => l.Contains("Component 'decoder'", StringComparison.Ordinal));
        Assert.NotEmpty(ModelPackage.Inspect(package).ArtifactSets);

        var result = await Transcribe(package, "vulkan", WavFile.Read(SpeechEnvironment.Jfk), new SpeechRecognitionOptions());
        Assert.Contains("ask not what your country can do for you", result.Text, StringComparison.Ordinal);
    }

    /// <summary>Removes the scratch directory.</summary>
    public void Dispose()
    {
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    /// <summary>Transcribes through the service container, as an application does.</summary>
    private static async Task<SpeechRecognitionResult> Transcribe(string path, string device, AudioBuffer audio, SpeechRecognitionOptions options)
    {
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            });
        await using var provider = services.BuildServiceProvider();
        return await provider.GetRequiredService<ISpeechRecognizer>().TranscribeAsync(audio, options);
    }

    /// <summary>Collects the plain messages of a package operation, synchronously.</summary>
    private sealed class MessageLog(List<string> lines) : IProgress<PackageProgress>
    {
        public void Report(PackageProgress value)
        {
            if (value is not PrecompileProgress)
            {
                lines.Add(value.Message);
            }
        }
    }
}
