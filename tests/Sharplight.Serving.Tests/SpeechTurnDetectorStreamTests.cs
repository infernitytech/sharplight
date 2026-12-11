using Sharplight.AspNetCore;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The realtime turn detection over a voice activity stream (#2873): every sample is analyzed once, a 10 ms frame is classified as soon as the detector frames
/// covering it are complete (no 100 ms chunks, no 500 ms re-analysis), and the turns do not depend on how the audio arrives.
/// </summary>
public sealed class SpeechTurnDetectorStreamTests
{
    private const int Rate = 24000;

    private static float[] Tone(int samples) => [.. Enumerable.Range(0, samples).Select(i => MathF.Sin(i * 0.05f) * 0.5f)];

    private static float[] Noise(int samples) => [.. Enumerable.Range(0, samples).Select(i => i % 2 == 0 ? 0.5f : -0.5f)];

    [Fact]
    public async Task Turns_do_not_depend_on_the_piece_sizes_and_start_within_two_detector_frames()
    {
        float[] audio = [.. Noise(12000), .. Tone(24000), .. Noise(24000), .. Tone(6000)];
        var whole = await RunAsync(audio, [audio.Length]);
        var pieces = await RunAsync(audio, [480, 7, 1000, 1, 2400, 333]);

        Assert.Equal(whole.Events, pieces.Events);
        // Two turns: the tone after the first noise (started with 300 ms of prefix padding, stopped 500 ms into the noise), and the final tone, open until the flush.
        // The fake's detector frames at 24 kHz are 768 samples: the first all-tone frame starts at 12288 (10 ms frame 12240), the last ends at 35328 (10 ms frame
        // 35280..35520), the second tone's first all-tone frame starts at 60672 (10 ms frame 60480).
        Assert.Equal(["start 5040", "stop 47520", "start 53280"], pieces.Events);
        // The turn opened before the audio was two detector frames past the tone's start.
        Assert.True(pieces.PushedAtFirstStart - 12000 <= 2 * 768, $"the turn started after {pieces.PushedAtFirstStart} samples");
        Assert.Equal((47520 - 5040) + (audio.Length - 53280), whole.TurnSamples);
        Assert.Equal(whole.TurnSamples, pieces.TurnSamples);
    }

    private static async Task<(List<string> Events, long PushedAtFirstStart, long TurnSamples)> RunAsync(float[] audio, int[] sizes)
    {
        var detector = new FakeVoiceActivityDetector();
        using var turns = new SpeechTurnDetector(RealtimeTurnDetection.Default, Rate, new VoiceActivityFrameClassifier(detector, Rate, RealtimeTurnDetection.Default.Threshold));
        var events = new List<string>();
        long pushed = 0;
        long firstStart = -1;
        long turnSamples = 0;
        Task Started(long start)
        {
            events.Add($"start {start}");
            firstStart = firstStart < 0 ? pushed : firstStart;
            return Task.CompletedTask;
        }

        Task Audio(ReadOnlyMemory<float> samples)
        {
            turnSamples += samples.Length;
            return Task.CompletedTask;
        }

        Task Stopped(long end)
        {
            events.Add($"stop {end}");
            return Task.CompletedTask;
        }

        for (int offset = 0, k = 0; offset < audio.Length; k++)
        {
            int size = Math.Min(sizes[k % sizes.Length], audio.Length - offset);
            pushed = offset + size;
            await turns.Push(audio.AsMemory(offset, size), offset, Started, Audio, Stopped, TestContext.Current.CancellationToken);
            offset += size;
        }

        await turns.Flush(Started, Audio, Stopped, TestContext.Current.CancellationToken);
        return (events, firstStart, turnSamples);
    }
}
