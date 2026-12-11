using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// The stateful voice activity stream (#2873) over every Silero form the importers read: the whole-buffer probabilities against the reference streaming loop of
/// silero-vad on onnxruntime (tools/audio-reference/reference_silero_stream.py), and the stream fed in pieces of any size against the whole-buffer analysis.
/// </summary>
public class SileroVadStreamTests
{
    private const string Op15 = "silero-vad/silero_vad_16k_op15.onnx";

    // Piece sizes that cross frame boundaries in every way: single samples, less than the context, exactly a frame, a frame and one.
    private static readonly int[] s_pieces = [1, 7, 160, 333, 512, 513, 1000, 4096, 63, 64, 65];

    public static TheoryData<string, string, string> Forms()
    {
        var data = new TheoryData<string, string, string>();
        (string File, string Reference)[] forms =
        [
            (Op15, "v6.3-op15"),
            ("silero-vad/v6.3/silero_vad.onnx", "v6.3"),
            ("silero-vad/v5.1.2/silero_vad.onnx", "v5.1.2"),
            ("silero-vad/ggml-silero-v5.1.2.bin", "ggml-v5.1.2"),
            ("silero-vad/ggml-silero-v6.2.0.bin", "ggml-v6.2.0"),
            // transcribe.cpp's GGUF (handy-computer/silero-vad-v6.2-gguf), and the same schema written by tools/audio-reference/silero_vad_gguf.py from the op15
            // export (f32, so the op15 reference holds).
            ("silero-vad/silero-vad-v6.2-F32.gguf", "gguf-v6.2"),
            ("silero-vad/silero-vad-v6.3.gguf", "v6.3-op15"),
        ];
        foreach (var (file, reference) in forms)
        {
            foreach (string clip in (string[])["jfk", "librispeech-1272-128104-0004"])
            {
                data.Add(file, reference, clip);
            }
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(Forms))]
    public async Task Streaming_in_pieces_matches_the_reference_loop(string file, string reference, string clip)
    {
        string wav = Wav(clip);
        string refs = $"silero_stream_{reference}_{clip}.f32";
        AudioModels.Require(AudioModels.Model(file), wav, AudioModels.Reference(refs));
        using var model = AudioModels.Load(AudioModels.Open(false), AudioModels.Model(file));
        using var detector = AudioModels.Client<IVoiceActivityDetector>(model);
        var audio = WavFile.Read(wav);
        var ct = TestContext.Current.CancellationToken;

        using var whole = await detector.GetProbabilitiesAsync(audio, ct);
        var expected = AudioModels.Floats(refs);
        Assert.Equal(expected.Length, whole.Length);
        float worst = whole.ToArray().Zip(expected, (a, b) => MathF.Abs(a - b)).Max();
        ParityReport.Write($"silero stream {Path.GetFileName(file)} {clip}: largest probability difference to the reference loop {worst:E2}");
        // The CPU runs every form within 3.5e-6 of the reference loop (2026-12-11).
        Assert.True(worst < 2e-5f, $"largest probability difference {worst}");

        using var stream = detector.CreateStream();
        Assert.Equal(16000, stream.SampleRate);
        Assert.Equal(TimeSpan.FromMilliseconds(32), stream.FrameDuration);
        for (int round = 0; round < 2; round++)
        {
            // The same audio twice: Flush starts the stream over.
            Assert.Equal(whole.ToArray(), await StreamAsync(stream, audio.Samples, ct));
        }

        // Reset in the middle: the audio after it is analyzed from a fresh state.
        using (stream.Push(audio.Samples.Span[..5000], ct))
        {
            stream.Reset();
        }

        Assert.Equal(0, stream.FrameCount);
        Assert.Equal(whole.ToArray(), await StreamAsync(stream, audio.Samples, ct));
    }

    /// <summary>A stream at another rate resamples on the fly and gives the probabilities of the whole-buffer analysis of the same audio, which resamples it at once.</summary>
    [Theory]
    [InlineData(48000)]
    [InlineData(24000)]
    [InlineData(8000)]
    public async Task A_stream_at_another_rate_matches_the_whole_buffer_analysis(int rate)
    {
        string wav = Wav("jfk");
        AudioModels.Require(AudioModels.Model(Op15), wav);
        using var model = AudioModels.Load(AudioModels.Open(false), AudioModels.Model(Op15));
        using var detector = AudioModels.Client<IVoiceActivityDetector>(model);
        var audio = WavFile.Read(wav).Resample(rate);
        var ct = TestContext.Current.CancellationToken;

        using var whole = await detector.GetProbabilitiesAsync(audio, ct);
        using var stream = detector.CreateStream(rate);
        Assert.Equal(rate, stream.SampleRate);
        Assert.Equal(whole.ToArray(), await StreamAsync(stream, audio.Samples, ct));
    }

    /// <summary>Streams of one detector keep their own state: two recordings pushed alternately give each one's own probabilities.</summary>
    [Fact]
    public async Task Interleaved_streams_keep_their_own_state()
    {
        string first = Wav("jfk");
        string second = Wav("librispeech-1272-128104-0004");
        AudioModels.Require(AudioModels.Model(Op15), first, second);
        using var model = AudioModels.Load(AudioModels.Open(false), AudioModels.Model(Op15));
        using var detector = AudioModels.Client<IVoiceActivityDetector>(model);
        var a = WavFile.Read(first);
        var b = WavFile.Read(second);
        var ct = TestContext.Current.CancellationToken;
        using var expectedA = await detector.GetProbabilitiesAsync(a, ct);
        using var expectedB = await detector.GetProbabilitiesAsync(b, ct);

        using var streamA = detector.CreateStream();
        using var streamB = detector.CreateStream();
        var gotA = new List<float>();
        var gotB = new List<float>();
        const int Piece = 1234;
        for (int offset = 0; offset < Math.Max(a.FrameCount, b.FrameCount); offset += Piece)
        {
            var pushA = Task.Run(() => Collect(streamA, a.Samples, offset, Piece, gotA, ct), ct);
            var pushB = Task.Run(() => Collect(streamB, b.Samples, offset, Piece, gotB, ct), ct);
            await Task.WhenAll(pushA, pushB);
        }

        using (var tail = streamA.Flush(ct))
        {
            gotA.AddRange(tail.ToArray());
        }

        using (var tail = streamB.Flush(ct))
        {
            gotB.AddRange(tail.ToArray());
        }

        Assert.Equal(expectedA.ToArray(), gotA);
        Assert.Equal(expectedB.ToArray(), gotB);
    }

    private static void Collect(IVoiceActivityStream stream, ReadOnlyMemory<float> samples, int offset, int piece, List<float> into, CancellationToken ct)
    {
        if (offset < samples.Length)
        {
            using var probabilities = stream.Push(samples.Span.Slice(offset, Math.Min(piece, samples.Length - offset)), ct);
            into.AddRange(probabilities.ToArray());
        }
    }

    // Pushes the samples in the pieces of s_pieces, through all three push forms in turn, then flushes.
    private static async Task<float[]> StreamAsync(IVoiceActivityStream stream, ReadOnlyMemory<float> samples, CancellationToken ct)
    {
        var result = new List<float>();
        long frames = stream.FrameCount;
        for (int offset = 0, k = 0; offset < samples.Length; k++)
        {
            int size = Math.Min(s_pieces[k % s_pieces.Length], samples.Length - offset);
            var piece = samples.Slice(offset, size);
            switch (k % 3)
            {
                case 0:
                    {
                        using var p = stream.Push(piece.Span, ct);
                        result.AddRange(p.ToArray());
                        break;
                    }

                case 1:
                    {
                        var span = new float[stream.GetFrameCount(size)];
                        int written = stream.Push(piece.Span, span, ct);
                        Assert.Equal(span.Length, written);
                        result.AddRange(span);
                        break;
                    }

                default:
                    {
                        using var p = await stream.ProcessAsync(piece, ct);
                        result.AddRange(p.ToArray());
                        break;
                    }
            }

            offset += size;
            Assert.Equal(frames + result.Count, stream.FrameCount);
        }

        using var tail = stream.Flush(ct);
        result.AddRange(tail.ToArray());
        Assert.Equal(0, stream.FrameCount);
        return [.. result];
    }

    private static string Wav(string clip) => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio", clip + ".wav");
}
