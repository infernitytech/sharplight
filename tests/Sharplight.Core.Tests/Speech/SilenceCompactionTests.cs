using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>
/// Long pauses shortened before Whisper decodes (#2871, <see cref="SilenceCompaction"/>): which stretches are cut, the shortened samples, and the
/// times moved back to the recording.
/// </summary>
public sealed class SilenceCompactionTests
{
    private const int Rate = 16000;

    /// <summary>Speech without a pause of 2 s (pauses of 0.5 and 1.9 s) is left as it is.</summary>
    [Fact]
    public void ShortPausesAreKept()
    {
        var samples = Build((Tone, 3.0), (Quiet, 0.5), (Tone, 2.0), (Quiet, 1.9), (Tone, 2.0));
        Assert.Null(SilenceCompaction.Find(samples, Rate));
    }

    /// <summary>A pause of 10 s between two passages keeps 0.5 s at each end; the samples around it are copied unchanged.</summary>
    [Fact]
    public void LongPauseKeepsHalfASecondAtEachEnd()
    {
        var samples = Build((Tone, 4.0), (Quiet, 10.0), (Tone, 3.0));
        var compaction = SilenceCompaction.Find(samples, Rate);
        Assert.NotNull(compaction);
        Assert.Equal([(0, (int)(4.5 * Rate)), ((int)(13.5 * Rate), samples.Length)], compaction.Kept);
        Assert.Equal((int)(8.0 * Rate), compaction.Length);

        var compacted = new float[compaction.Length];
        compaction.Compact(samples, compacted);
        Assert.Equal(samples.AsSpan(0, (int)(4.5 * Rate)).ToArray(), compacted.AsSpan(0, (int)(4.5 * Rate)).ToArray());
        Assert.Equal(samples.AsSpan((int)(13.5 * Rate)).ToArray(), compacted.AsSpan((int)(4.5 * Rate)).ToArray());
    }

    /// <summary>Leading and trailing silence are shortened too, and a noise floor counts as quiet (12 dB below the speech).</summary>
    [Fact]
    public void LeadingAndTrailingPausesOverANoiseFloor()
    {
        var samples = Build((Noise, 6.0), (Tone, 5.0), (Noise, 3.0), (Tone, 2.0), (Noise, 4.05));
        var compaction = SilenceCompaction.Find(samples, Rate);
        Assert.NotNull(compaction);
        Assert.Equal(
            [(0, (int)(0.5 * Rate)), ((int)(5.5 * Rate), (int)(11.5 * Rate)), ((int)(13.5 * Rate), (int)(16.5 * Rate)), (samples.Length - (int)(0.5 * Rate), samples.Length)],
            compaction.Kept);
    }

    /// <summary>Times in the shortened recording map back through the cuts; at a cut a start belongs to the later range, an end to the earlier one.</summary>
    [Fact]
    public void TimesMoveBackToTheRecording()
    {
        var compaction = SilenceCompaction.Find(Build((Tone, 4.0), (Quiet, 10.0), (Tone, 3.0)), Rate)!;
        Assert.Equal(TimeSpan.FromSeconds(1.25), compaction.ToRecording(TimeSpan.FromSeconds(1.25), isEnd: false));
        Assert.Equal(TimeSpan.FromSeconds(4.5), compaction.ToRecording(TimeSpan.FromSeconds(4.5), isEnd: true));
        Assert.Equal(TimeSpan.FromSeconds(13.5), compaction.ToRecording(TimeSpan.FromSeconds(4.5), isEnd: false));
        Assert.Equal(TimeSpan.FromSeconds(15.0), compaction.ToRecording(TimeSpan.FromSeconds(6.0), isEnd: true));
        // Whisper's last timestamp may lie past the audio (the window is padded to 30 s).
        Assert.Equal(TimeSpan.FromSeconds(19.0), compaction.ToRecording(TimeSpan.FromSeconds(10.0), isEnd: true));

        var segment = new TranscriptionSegment
        {
            Start = TimeSpan.FromSeconds(3.0),
            End = TimeSpan.FromSeconds(6.0),
            Text = " one two",
            Words = [new WordTiming("one", TimeSpan.FromSeconds(3.0), TimeSpan.FromSeconds(4.0)), new WordTiming("two", TimeSpan.FromSeconds(5.0), TimeSpan.FromSeconds(6.0))],
        };
        var moved = compaction.ToRecording(segment);
        Assert.Equal(TimeSpan.FromSeconds(3.0), moved.Start);
        Assert.Equal(TimeSpan.FromSeconds(15.0), moved.End);
        Assert.Equal(TimeSpan.FromSeconds(14.0), moved.Words[1].Start);
        Assert.Equal(" one two", moved.Text);
    }

    private const int Tone = 0;
    private const int Quiet = 1;
    private const int Noise = 2;

    // Pieces of a recording: a 220 Hz tone at -12 dBFS, digital silence, or a noise floor at -60 dBFS.
    private static float[] Build(params (int Kind, double Seconds)[] pieces)
    {
        var random = new Random(2871);
        var samples = new List<float>();
        foreach (var (kind, seconds) in pieces)
        {
            int count = (int)Math.Round(seconds * Rate);
            for (int i = 0; i < count; i++)
            {
                samples.Add(kind switch
                {
                    Tone => 0.25f * MathF.Sin(2 * MathF.PI * 220 * samples.Count / Rate),
                    Noise => 0.001f * (float)((random.NextDouble() * 2) - 1) * 1.7f,
                    _ => 0f,
                });
            }
        }

        return [.. samples];
    }
}
