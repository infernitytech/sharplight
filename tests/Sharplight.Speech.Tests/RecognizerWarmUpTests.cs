using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Speech recognizers prepared at load (#1463, <see cref="TaskLoadOptions.WarmUp"/>): the graphs compile and a second of silence runs through
/// them in <see cref="TaskClientProvider.CreateAsync{TClient}"/>, so the first transcription compiles nothing (before, canary-180m-flash's first
/// request on Metal compiled all three graphs: 5 s against 55 ms warm). transcribe.cpp's GGUFs in <c>~/models/speech-gguf</c>: an
/// encoder-decoder (Canary), a transducer (Parakeet) and Whisper.
/// </summary>
public sealed class RecognizerWarmUpTests
{
    /// <summary>The models and devices.</summary>
    public static TheoryData<string, string> Cases() => new()
    {
        { "canary-180m-flash-Q8_0.gguf", "cpu" },
        { "canary-180m-flash-Q8_0.gguf", "vulkan" },
        { "parakeet-ultra-Q8_0.gguf", "vulkan" },
        { "whisper-large-v3-turbo-Q8_0.gguf", "vulkan" },
    };

    /// <summary>The first transcription after a prepared load adds no compile work to the model's load statistics.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task FirstTranscriptionCompilesNothing(string file, string device)
    {
        string path = SpeechEnvironment.SpeechGguf(file);
        Assert.SkipUnless(SpeechEnvironment.Available(path, device), $"{path}, jfk.wav or the {device} device is missing.");
        var slot = new DeviceSlot { Device = SpeechEnvironment.Device(device)! };
        using var model = await TaskModel.LoadAsync(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [slot] }, TestContext.Current.CancellationToken);

        using var recognizer = await TestHost.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model, TestContext.Current.CancellationToken);
        var prepared = model.LoadStatistics;
        var result = await recognizer.TranscribeAsync(WavFile.Read(SpeechEnvironment.Jfk), new SpeechRecognitionOptions { Language = "en" },
            TestContext.Current.CancellationToken);
        var after = model.LoadStatistics;

        TestContext.Current.TestOutputHelper?.WriteLine($"{file} {device}: prepared {prepared}; {result.Text}");
        Assert.Contains("ask not what your country can do for you", result.Text, StringComparison.OrdinalIgnoreCase);
        Assert.True(prepared.TimeOf(LoadStage.Compiling) > TimeSpan.Zero, "CreateAsync compiled nothing.");
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }
}
