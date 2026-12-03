using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Cache-aware streaming of Nemotron 3.5 ASR (#961): the streaming encoder graph (<see cref="ConformerStreamEncoder"/>) gives the offline encoder's rows chunk
/// by chunk, and live transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>, natively streamed) gives the offline words with their times. Runs on the
/// real checkpoint (<c>nemotron-3.5-asr-streaming-0.6b</c>) and on <c>tiny-random-nemotron-3.5-asr</c> (random weights in the release's layout with its
/// tokenizer and front end, written by <c>tools/make_tiny_nemotron_asr.py</c>), on the CPU and on the GPU.
/// </summary>
public sealed class NemotronAsrLiveTests
{
    /// <summary>The models, recordings and devices.</summary>
    public static TheoryData<string, string, string> Cases()
    {
        var cases = new TheoryData<string, string, string>();
        foreach (string model in new[] { "tiny-random-nemotron-3.5-asr", "nemotron-3.5-asr-streaming-0.6b" })
        {
            foreach (string clip in new[] { SpeechEnvironment.JfkName, SpeechEnvironment.LibriSpeechName })
            {
                cases.Add(model, clip, "cpu");
                cases.Add(model, clip, "vulkan");
            }
        }

        return cases;
    }

    /// <summary>The streaming encoder's rows, run by run (one chunk, then several), equal the offline encoder's rows over the whole recording.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void StreamingEncoderGivesTheOfflineRows(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }] }, TestContext.Current.CancellationToken);
        Assert.True(ConformerStreamEncoder.Supports(model));
        var samples = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1).Samples.ToArray();
        var features = AudioFeatureExtractors.Create(model).Extract(samples);
        int frames = Math.Min(features.Frames, samples.Length / 160);
        using var offline = new SpeechEncoder(model, WellKnown.EncoderOutput);
        offline.SelectLanguage(null);
        var window = new float[features.Channels * frames];
        features.CopyWindow(0, frames, window);
        offline.Encode(window, frames);
        var expected = offline.Output.ToArray();
        using var stream = new ConformerStreamEncoder(model, TestContext.Current.CancellationToken);
        stream.Reset();
        Assert.Equal(offline.Rows, stream.RowsOf(frames));
        var rows = new List<float>();
        int total = stream.RowsOf(frames);
        int run = 0;
        while (stream.Rows < total)
        {
            // Runs of 1, 2, 3, ... chunks, the last one partial.
            int last = Math.Min(total, Math.Min(stream.RunEnd(total), stream.Rows + (++run * stream.ChunkRows)));
            long start = stream.WindowStart(stream.Rows);
            int count = (int)(Math.Min(frames, stream.FramesFor(last)) - start);
            var part = new float[features.Channels * count];
            features.CopyWindow((int)start, count, part);
            rows.AddRange(stream.Encode(part, count, last, offline.PromptVector()).ToArray());
        }

        Assert.Equal(expected.Length, rows.Count);
        double error = 0;
        double scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error = Math.Max(error, Math.Abs(expected[i] - rows[i]));
            scale = Math.Max(scale, Math.Abs(expected[i]));
        }

        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: {total} rows in {run} runs, max abs error {error:G3} of max abs {scale:G3}");
        Assert.True(error <= 1e-4 * Math.Max(scale, 1), $"streaming rows differ from the offline rows by {error:G3} (max abs {scale:G3})");
    }

    /// <summary>Live transcription with audio arriving in pieces gives the offline transcription's words and times, partly before the audio ends.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task LiveTranscriptionGivesTheOfflineWords(string name, string clip, string device)
    {
        string path = SpeechEnvironment.HuggingFace(name);
        Skip(path, clip, device);
        var services = new ServiceCollection().AddSharplight()
            .AddSpeechRecognizer(o =>
            {
                o.ModelPath = path;
                o.Devices = [new DeviceSlot { Device = SpeechEnvironment.Device(device)! }];
            });
        await using var provider = services.BuildServiceProvider();
        var recognizer = provider.GetRequiredService<ISpeechRecognizer>();
        Assert.True(recognizer.GetService(typeof(FrameSpeechRecognizer)) is FrameSpeechRecognizer { StreamsNatively: true });
        var audio = WavFile.Read(SpeechEnvironment.Audio(clip)).ConvertTo(16000, 1);
        var samples = audio.Samples.ToArray();
        var whole = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word }, TestContext.Current.CancellationToken);
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(320) } };
        var updates = new List<SpeechRecognitionUpdate>();
        await foreach (var update in recognizer.TranscribeLiveAsync(Pieces(samples, 2731), options, TestContext.Current.CancellationToken))
        {
            updates.Add(update);
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        var words = finals.SelectMany(f => f.Words).ToList();
        var expected = whole.Segments.SelectMany(s => s.Words).ToList();
        var duration = TimeSpan.FromSeconds(samples.Length / 16000.0);
        TestContext.Current.TestOutputHelper?.WriteLine($"{name} {clip} {device}: {finals.Count} final / {updates.Count - finals.Count} partial updates, "
            + $"{finals.Count(f => f.Received < duration)} final before the audio ended; offline: {whole.Text}");
        Assert.Equal(expected.Select(w => w.Text.Trim()), words.Select(w => w.Text.Trim()));
        for (int i = 0; i < words.Count; i++)
        {
            Assert.Equal(expected[i].Start.TotalSeconds, words[i].Start.TotalSeconds, 1e-6);
            Assert.Equal(expected[i].End.TotalSeconds, words[i].End.TotalSeconds, 1e-6);
        }

        Assert.Equal(string.Join(" ", whole.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), string.Concat(finals.Select(f => f.Text)));
        if (words.Count > 2)
        {
            Assert.Contains(finals, f => f.Received < duration);
        }

        static async IAsyncEnumerable<AudioBuffer> Pieces(float[] samples, int piece)
        {
            // At eight times real time, so the model runs while the audio arrives.
            for (int at = 0; at < samples.Length; at += piece)
            {
                await Task.Delay(piece * 1000 / 16000 / 8);
                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(piece, samples.Length - at)), 16000);
            }
        }
    }

    private static void Skip(string path, string clip, string device)
    {
        if (!SpeechEnvironment.Available(path, device) || !File.Exists(SpeechEnvironment.Audio(clip)))
        {
            Assert.Skip($"{path}, {clip}.wav or the {device} device is missing.");
        }
    }
}
