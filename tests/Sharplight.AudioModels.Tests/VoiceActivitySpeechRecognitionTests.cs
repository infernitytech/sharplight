using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.AudioModels.Tests;

/// <summary>Voice activity detection as the pre-segmentation of long-form speech recognition.</summary>
public class VoiceActivitySpeechRecognitionTests
{
    [Fact]
    public async Task Windows_group_speech_and_keep_the_recording_timeline()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string wav = Path.Combine(home, "models", "audio", "librispeech-1272-128104-0004.wav");
        string recognizerPath = Path.Combine(home, "models", "hf", "moonshine-tiny");
        AudioModels.Require(AudioModels.Model("silero-vad/silero_vad_16k_op15.onnx"), wav, recognizerPath);
        using var vadModel = AudioModels.Load(AudioModels.Open(gpu: false), AudioModels.Model("silero-vad/silero_vad_16k_op15.onnx"));
        using var detector = AudioModels.Client<IVoiceActivityDetector>(vadModel);
        using var asrModel = AudioModels.Load(AudioModels.Open(gpu: false), recognizerPath);
        using var recognizer = AudioModels.Services.GetRequiredService<TaskClientProvider>().Create<ISpeechRecognizer>(asrModel);
        var audio = WavFile.Read(wav);

        var plain = await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        var segmented = await recognizer.WithVoiceActivityDetector(detector).TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new() }, TestContext.Current.CancellationToken);

        Assert.NotEmpty(segmented.Segments);
        Assert.True(segmented.Segments[^1].End <= audio.Duration + TimeSpan.FromSeconds(1));
        Assert.True(segmented.Segments.Zip(segmented.Segments.Skip(1), (a, b) => a.Start <= b.Start).All(ordered => ordered));
        var words = (string text) => text.ToLowerInvariant().Split([' ', ',', '.', '?', '!'], StringSplitOptions.RemoveEmptyEntries).ToHashSet();
        var reference = words(plain.Text);
        double shared = words(segmented.Text).Count(reference.Contains) / (double)reference.Count;
        Assert.True(shared > 0.8, $"The pre-segmented transcript shares {shared:P0} of the plain transcript's words.");
        await Assert.ThrowsAsync<InvalidOperationException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new() }, TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task The_detector_is_attached_to_the_recognizer_or_resolved_from_its_container()
    {
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string wav = Path.Combine(home, "models", "audio", "librispeech-1272-128104-0004.wav");
        string recognizerPath = Path.Combine(home, "models", "hf", "moonshine-tiny");
        string vadPath = AudioModels.Model("silero-vad/silero_vad_16k_op15.onnx");
        AudioModels.Require(vadPath, wav, recognizerPath);
        var audio = WavFile.Read(wav);

        var cpu = AudioModels.Open(gpu: false);
        var keyed = new ServiceCollection()
            .AddSharplight()
            .AddTaskClient<IVoiceActivityDetector>(options =>
            {
                options.ModelPath = vadPath;
                options.Devices = [cpu];
            }, "vad")
            .AddTaskClient<ISpeechRecognizer>(options =>
            {
                options.ModelPath = recognizerPath;
                options.Devices = [cpu];
            })
            .BuildServiceProvider();
        var recognizer = keyed.GetRequiredService<ISpeechRecognizer>();
        await Assert.ThrowsAsync<InvalidOperationException>(() => recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new() }, TestContext.Current.CancellationToken));
        var withKeyed = recognizer.WithVoiceActivityDetector(keyed.GetRequiredKeyedService<IVoiceActivityDetector>("vad"));
        var segmented = await withKeyed.TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new() }, TestContext.Current.CancellationToken);
        Assert.NotEmpty(segmented.Segments);
        Assert.Equal((await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken)).Text, (await withKeyed.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken)).Text);
        await keyed.DisposeAsync();

        var unkeyed = new ServiceCollection()
            .AddSharplight()
            .AddTaskClient<IVoiceActivityDetector>(options =>
            {
                options.ModelPath = vadPath;
                options.Devices = [cpu];
            })
            .AddTaskClient<ISpeechRecognizer>(options =>
            {
                options.ModelPath = recognizerPath;
                options.Devices = [cpu];
            })
            .BuildServiceProvider();
        var again = await unkeyed.GetRequiredService<ISpeechRecognizer>().TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new() }, TestContext.Current.CancellationToken);
        Assert.Equal(segmented.Text, again.Text);
        await unkeyed.DisposeAsync();
    }
}
