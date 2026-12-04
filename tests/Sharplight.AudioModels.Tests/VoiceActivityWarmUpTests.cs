using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// Voice activity detectors prepared at load (#1468, <see cref="TaskLoadOptions.WarmUp"/>): <see cref="TaskClientProvider.CreateAsync{TClient}"/> runs a
/// second of silence through the detector, so the first request compiles nothing (the model's <see cref="TaskModel.LoadStatistics"/> stay as
/// the preparation left them).
/// </summary>
public sealed class VoiceActivityWarmUpTests
{
    /// <summary>The first detection after a prepared load adds no compile work to the model's load statistics.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task FirstDetectionCompilesNothing(bool gpu)
    {
        string path = AudioModels.Model("silero-vad/silero_vad_16k_op15.onnx");
        string wav = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio", "jfk.wav");
        AudioModels.Require(path, wav);
        var ct = TestContext.Current.CancellationToken;
        using var model = await TaskModel.LoadAsync(AudioModels.Services.GetRequiredService<ModelLoader>(),
            new TaskLoadOptions { ModelPath = path, Devices = [AudioModels.Open(gpu)] }, ct);
        var stopwatch = Stopwatch.StartNew();
        using var detector = await AudioModels.Services.GetRequiredService<TaskClientProvider>().CreateAsync<IVoiceActivityDetector>(model, ct);
        var prepareTime = stopwatch.Elapsed;
        var prepared = model.LoadStatistics;
        var audio = WavFile.Read(wav);
        stopwatch.Restart();
        var segments = await detector.DetectAsync(audio, null, ct);
        var firstTime = stopwatch.Elapsed;
        var after = model.LoadStatistics;
        stopwatch.Restart();
        await detector.DetectAsync(audio, null, ct);
        var warmTime = stopwatch.Elapsed;

        TestContext.Current.TestOutputHelper?.WriteLine(
            $"silero {AudioModels.Provider(gpu)}: create + prepare {prepareTime.TotalMilliseconds:F0} ms, first request {firstTime.TotalMilliseconds:F1} ms, warm {warmTime.TotalMilliseconds:F1} ms; prepared {prepared}");
        Assert.NotEmpty(segments);
        Assert.Equal(prepared.Code, after.Code);
        Assert.Equal(prepared.TimeOf(LoadStage.Compiling), after.TimeOf(LoadStage.Compiling));
        Assert.Equal(prepared.TimeOf(LoadStage.DeviceCompiling), after.TimeOf(LoadStage.DeviceCompiling));
    }
}
