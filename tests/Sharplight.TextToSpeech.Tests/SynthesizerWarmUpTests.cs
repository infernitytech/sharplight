using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Speech synthesizers prepared at load (#1468, <see cref="TaskLoadOptions.WarmUp"/>): <see cref="TaskClientProvider.CreateAsync{TClient}"/> synthesizes
/// a short fixed text, which compiles every graph a request runs, so the first request compiles nothing (the model's
/// <see cref="TaskModel.LoadStatistics"/> stay as the preparation left them).
/// </summary>
public sealed class SynthesizerWarmUpTests
{
    /// <summary>The models and devices.</summary>
    public static TheoryData<string, bool> Cases() => new()
    {
        { "kokoro", false },
        { "kokoro", true },
        { "pocket-tts", false },
        { "pocket-tts", true },
        { "Qwen3-TTS-12Hz-0.6B-CustomVoice", true },
    };

    /// <summary>The first synthesis after a prepared load adds no compile work to the model's load statistics.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task FirstSynthesisCompilesNothing(string name, bool gpu)
    {
        string path = name switch
        {
            "kokoro" => TtsModels.Kokoro,
            "pocket-tts" => TtsModels.PocketTts,
            _ => TtsModels.Qwen3Tts,
        };
        Assert.SkipUnless(Directory.Exists(path), $"{path} not present");
        var ct = TestContext.Current.CancellationToken;
        using var model = await TaskModel.LoadAsync(TtsModels.Services.GetRequiredService<ModelLoader>(),
            new TaskLoadOptions { ModelPath = path, Devices = [TtsModels.Open(gpu)] }, ct);
        var stopwatch = Stopwatch.StartNew();
        using var synthesizer = await TtsModels.Services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechSynthesizer>(model, ct);
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        stopwatch.Restart();
        var first = await synthesizer.SynthesizeAsync("The quick brown fox jumps over the lazy dog.", null, ct);
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        var warm = await synthesizer.SynthesizeAsync("The quick brown fox jumps over the lazy dog.", null, ct);
        var warmTime = stopwatch.Elapsed;

        TestContext.Current.TestOutputHelper?.WriteLine(
            $"{name} {(gpu ? TestGpu.ProviderName : "cpu")}: create + prepare {prepareTime.TotalMilliseconds:F0} ms, first request {firstTime.TotalMilliseconds:F0} ms "
            + $"({first.Audio.Duration.TotalSeconds:F2} s audio), warm {warmTime.TotalMilliseconds:F0} ms ({warm.Audio.Duration.TotalSeconds:F2} s); prepared {prepared}");
        Assert.True(first.Audio.FrameCount > 0);
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }
}
