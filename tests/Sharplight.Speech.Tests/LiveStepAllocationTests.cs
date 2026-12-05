using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Runtime;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// The bytes a steady-state native live step allocates on its thread (#1547, <see cref="GC.GetAllocatedBytesForCurrentThread"/> around each step):
/// the feature matrix, the Causal tower's embedding rows and the window padding are pooled, so what is left is small per-step bookkeeping
/// (updates, run parameters, position tables). Frame live (Nemotron ASR streaming, cache-aware) and Causal live (Voxtral Realtime) on the tiny models.
/// </summary>
[Collection(AllocationCollection.Name)]
public sealed class LiveStepAllocationTests
{
    /// <summary>The tiny models.</summary>
    public static TheoryData<string> Models() => new() { "tiny-random-nemotron-3.5-asr", "tiny-random-voxtral-realtime" };

    /// <summary>
    /// Streams the LibriSpeech clip at 320 ms steps, one step's audio after the other (so a busy machine never merges steps), and reports and bounds the
    /// median bytes of the steady-state steps.
    /// </summary>
    [Theory]
    [MemberData(nameof(Models))]
    public async Task SteadyStateStepAllocations(string model)
    {
        string path = SpeechEnvironment.HuggingFace(model);
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)))
        {
            Assert.Skip($"{path} or {SpeechEnvironment.LibriSpeechName}.wav is missing.");
        }

        await using var provider = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }];
            })
            .BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        var steps = new List<long>();
        using var stepped = new SemaphoreSlim(0);
        void Record(long bytes)
        {
            lock (steps)
            {
                steps.Add(bytes);
            }

            stepped.Release();
        }

        switch (recognizer.GetService(typeof(FrameSpeechRecognizer)) ?? recognizer.GetService(typeof(CausalAudioSpeechRecognizer)))
        {
            case FrameSpeechRecognizer { StreamsNatively: true } frame:
                frame.LiveStepAllocated = Record;
                break;
            case CausalAudioSpeechRecognizer { StreamsNatively: true } causal:
                causal.LiveStepAllocated = Record;
                break;
            default:
                Assert.Fail($"{model} does not stream natively.");
                break;
        }

        var samples = WavFile.Read(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)).ConvertTo(recognizer.SampleRate, 1).Samples.ToArray();
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(320) } };
        int updates = 0;
        await foreach (var _ in recognizer.TranscribeLiveAsync(Steps(samples, recognizer.SampleRate, recognizer.SampleRate / 1000 * 320, stepped), options, TestContext.Current.CancellationToken))
        {
            updates++;
        }

        // Steady state: past the first steps (compilation, first window) and before the last (the closing window).
        Assert.True(steps.Count > 10, $"{steps.Count} steps");
        var steady = steps.Skip(5).SkipLast(1).Order().ToList();
        long median = steady[steady.Count / 2];
        TestContext.Current.TestOutputHelper?.WriteLine($"{model}: {steps.Count} steps, {updates} updates; steady-state bytes per step: median {median:N0}, "
            + $"min {steady[0]:N0}, max {steady[^1]:N0}; samples per step {recognizer.SampleRate * 320 / 1000:N0} ({recognizer.SampleRate * 320 / 1000 * sizeof(float):N0} B of audio)");

        // Before #1547 the medians were 114 KB (Frame: the per-step feature matrix) and 36 KB (Causal: features, embedding row copies, padding arrays) on fedora-ws,
        // after #1547 69 KB and 15 KB. #1563 reuses the streaming encoder's per-run inputs, the transducer's token list, the CPU attention and strided-copy
        // scratch, the multimodal pass's token ids and the run parameters, builds the word timings without per-word copies and computes a live step's
        // log-mel frames on the calling thread: 12.5 KB and 2.5 KB. Frame's rest is mostly the updates themselves (the random tiny model emits ~40 tokens
        // per step, one string and one WordTiming per word).
        Assert.True(median < Bound(model), $"median {median:N0} B per step (bound {Bound(model):N0})");
    }

    // The bound of a steady-state step's median bytes: 12.5 KB / 2.5 KB measured after #1563 on fedora-ws, with headroom.
    private static long Bound(string model) => model.Contains("voxtral", StringComparison.Ordinal) ? 6_000 : 20_000;

    // The audio one update interval at a time: each piece after the previous one's step ran.
    private static async IAsyncEnumerable<AudioBuffer> Steps(float[] samples, int rate, int piece, SemaphoreSlim stepped)
    {
        for (int at = 0; at < samples.Length; at += piece)
        {
            if (at > 0)
            {
                Assert.True(await stepped.WaitAsync(TimeSpan.FromMinutes(2), TestContext.Current.CancellationToken), "no live step within 2 min");
            }

            yield return new AudioBuffer(samples.AsMemory(at, Math.Min(piece, samples.Length - at)), rate);
        }
    }
}
