using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.AudioModels.Tests;

/// <summary>Silero VAD v5 against onnxruntime: frame probabilities and the segments of the reference implementation on two clips.</summary>
public class SileroVadTests
{
    private const string Model = "silero-vad/silero_vad_16k_op15.onnx";

    [Theory]
    [InlineData(false, "jfk")]
    [InlineData(true, "jfk")]
    [InlineData(false, "librispeech-1272-128104-0004")]
    [InlineData(true, "librispeech-1272-128104-0004")]
    public async Task Probabilities_and_segments_match_the_reference(bool gpu, string clip)
    {
        string wav = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio", clip + ".wav");
        AudioModels.Require(AudioModels.Model(Model), wav, AudioModels.Reference($"silero_probs_{clip}.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        using var detector = AudioModels.Client<IVoiceActivityDetector>(model);
        var audio = WavFile.Read(wav);

        using var probabilities = await detector.GetProbabilitiesAsync(audio, TestContext.Current.CancellationToken);
        var expected = AudioModels.Floats($"silero_probs_{clip}.f32");
        Assert.Equal(expected.Length, probabilities.Length);
        float worst = probabilities.ToArray().Zip(expected, (a, b) => MathF.Abs(a - b)).Max();
        ParityReport.Write($"silero {AudioModels.Provider(gpu)} {clip}: largest probability difference {worst:E2}");
        Assert.True(worst < 1e-3f, $"largest probability difference {worst}");

        var segments = await detector.DetectAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        var reference = JsonSerializer.Deserialize<List<Dictionary<string, long>>>(File.ReadAllText(AudioModels.Reference($"silero_segments_{clip}.json")))!;
        Assert.Equal(reference.Select(r => (r["start"], r["end"])), segments.Select(s => (s.StartSample, s.EndSample)));
    }

    /// <summary>The probabilities are a <see cref="PooledBuffer{T}"/> from the model's pool (#1505): disposing them, and every DetectAsync, returns it.</summary>
    [Fact]
    public async Task Probabilities_go_back_to_the_models_pool()
    {
        string wav = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio", "jfk.wav");
        AudioModels.Require(AudioModels.Model(Model), wav);
        var pool = new CountingBufferPool();
        using var model = TaskModel.Load(AudioModels.Services.GetRequiredService<ModelLoader>(),
            new TaskLoadOptions { ModelPath = AudioModels.Model(Model), Devices = [AudioModels.Open(false)], BufferPool = pool }, TestContext.Current.CancellationToken);
        using var detector = AudioModels.Client<IVoiceActivityDetector>(model);
        int warmUp = pool.Rented;
        var audio = WavFile.Read(wav);

        var probabilities = await detector.GetProbabilitiesAsync(audio, TestContext.Current.CancellationToken);
        Assert.Equal(warmUp + 1, pool.Rented);
        Assert.Equal(1, pool.Outstanding);
        Assert.Equal((audio.ConvertTo(detector.SampleRate, 1).FrameCount + detector.FrameSamples - 1) / detector.FrameSamples, probabilities.Length);
        probabilities.Dispose();
        Assert.Equal(0, pool.Outstanding);

        var segments = await detector.DetectAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        Assert.NotEmpty(segments);
        Assert.Equal(warmUp + 2, pool.Rented);
        Assert.Equal(0, pool.Outstanding);
    }
}
