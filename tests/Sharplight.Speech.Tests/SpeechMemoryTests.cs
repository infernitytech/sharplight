using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// The memory a speech recognizer holds on a Metal GPU (#940): the weights once, not the mapped model file next to copies of them. Before
/// #940 Metal wrapped the whole mapped GGUF (wired while resident) while its Q8_0 matrices were also repacked into copies
/// (<c>Q8_0Split</c>), so a Q8_0 Parakeet or Whisper file was held about twice (on the M6: Parakeet Ultra +1469 MiB, Whisper large-v3-turbo
/// +1967 MiB; now +911 / +1154 MiB). The measure is the device's usage (<c>MTLDevice.currentAllocatedSize</c>, which counts wrapped
/// mappings as well as copies), not the process footprint: wired file pages are not part of <c>phys_footprint</c>, which barely moved.
/// Runs with <c>SHARPLIGHT_TEST_PROVIDER=metal</c> on a Mac; the GGUFs are transcribe.cpp's (handy-computer) in <c>~/models/speech-gguf</c>.
/// </summary>
[Collection(DeviceMemoryCollection.Name)]
public sealed class SpeechMemoryTests
{
    /// <summary>What a load and one transcription may hold beyond the model file: activations, states and the kernels' buffers.</summary>
    private const long ActivationAllowance = 512L << 20;

    /// <summary>The Q8_0 GGUFs (their matrices are repacked on GPUs, the rest is read in place).</summary>
    public static TheoryData<string> Files() => new()
    {
        "parakeet-ultra-Q8_0.gguf",
        "whisper-large-v3-turbo-Q8_0.gguf",
    };

    /// <summary>The device's usage grows by about the model file, not twice the file, while a recognizer is loaded on Metal.</summary>
    [Theory]
    [MemberData(nameof(Files))]
    public async Task MetalHoldsTheWeightsOnce(string file)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        var device = SpeechEnvironment.Device("vulkan");
        Assert.SkipUnless(device?.Info.Provider == "metal", "Needs the Metal device (SHARPLIGHT_TEST_PROVIDER=metal).");
        Assert.SkipUnless(SpeechEnvironment.Available(path, "vulkan"), $"{path} or jfk.wav is missing.");

        long before = device.GetMemoryInfo().Usage;
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = device }];
            });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var result = await recognizer.TranscribeAsync(WavFile.Read(SpeechEnvironment.Jfk), new SpeechRecognitionOptions(), TestContext.Current.CancellationToken);
        long grown = device.GetMemoryInfo().Usage - before;

        var info = new FileInfo(path);
        long fileBytes = ((FileInfo?)info.ResolveLinkTarget(returnFinalTarget: true) ?? info).Length;
        TestContext.Current.TestOutputHelper?.WriteLine($"{file}: device usage +{grown >> 20} MiB for a {fileBytes >> 20} MiB file; {result.Text}");
        Assert.Contains("ask not what your country can do for you", result.Text, StringComparison.OrdinalIgnoreCase);
        Assert.True(grown <= fileBytes + ActivationAllowance,
            $"The device's usage grew by {grown >> 20} MiB for a {fileBytes >> 20} MiB model file (at most {(fileBytes + ActivationAllowance) >> 20} MiB).");
    }
}
