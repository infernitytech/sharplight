using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Kyutai's delayed-streams STT (<c>kyutai/stt-1b-en_fr</c>; <c>SHARPLIGHT_MOSHI_STT</c> / <c>_REF</c> for <c>kyutai/stt-2.6b-en</c>) against the moshi package (CPU, f32;
/// <c>tools/make_moshi_stt_reference.py</c> on jfk.wav, greedy <c>LMGen</c> as delayed-streams-modeling's <c>stt_from_file_pytorch.py</c>): the 32-codebook Mimi codes of the
/// padded recording, the 33 input tokens of every step, the text logits and the temporal transformer's output along the reference's tokens (teacher forced), and the
/// transcription with its word times.
/// </summary>
public class MoshiSttTests
{
    private static string Reference => TtsModels.MoshiSttReference;

    private static JsonElement Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Reference, "meta.json"))).RootElement;

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name))).ToArray();

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name))).ToArray();

    private static void RequireFiles() => TtsModels.Require(Path.Combine(TtsModels.MoshiStt, "config.json"), Path.Combine(Reference, "lm_text_logits.f32"));

    // The reference's codes [streams, frames] as per-frame rows.
    private static int[][] Frames(string name, int frames)
    {
        var codes = Ints(name);
        int streams = codes.Length / frames;
        return [.. Enumerable.Range(0, frames).Select(f => Enumerable.Range(0, streams).Select(q => codes[(q * frames) + f]).ToArray())];
    }

    private static double RelativeRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        double error = 0;
        double energy = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            energy += (double)expected[i] * expected[i];
        }

        return Math.Sqrt(error / energy);
    }

    private static (int Top, float Margin) Top2(ReadOnlySpan<float> logits)
    {
        int best = Sampler.ArgMax(logits);
        float second = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (i != best && logits[i] > second)
            {
                second = logits[i];
            }
        }

        return (best, logits[best] - second);
    }

    /// <summary>A transformers <c>config.json</c> (Kyutai's <c>-trfs</c> ports) is not a moshi-package folder; the package's config with the same files is.</summary>
    [Fact]
    public void Importer_claims_only_moshi_package_configs()
    {
        string folder = Path.Combine(Path.GetTempPath(), $"moshi-config-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            // A safetensors file with the LM's marker tensors (one element each; the importer only reads the header to locate the folder).
            var header = "{\"text_emb.weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[0,4]},"
                + "\"text_linear.weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[4,8]},"
                + "\"emb.0.weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[8,12]}}";
            var bytes = System.Text.Encoding.UTF8.GetBytes(header);
            using (var file = File.Create(Path.Combine(folder, "model.safetensors")))
            {
                file.Write(BitConverter.GetBytes((long)bytes.Length));
                file.Write(bytes);
                file.Write(new byte[12]);
            }

            File.WriteAllBytes(Path.Combine(folder, "mimi.safetensors"), []);
            File.WriteAllBytes(Path.Combine(folder, "tok.model"), []);
            var importer = new Sharplight.Import.HuggingFace.MoshiImporter();
            File.WriteAllText(Path.Combine(folder, "config.json"),
                """{"architectures": ["KyutaiSpeechToTextForConditionalGeneration"], "model_type": "kyutai_speech_to_text", "codebook_vocab_size": 2049}""");
            Assert.False(importer.CanOpen(folder));
            File.WriteAllText(Path.Combine(folder, "config.json"),
                """{"card": 1, "n_q": 1, "dep_q": 0, "dim": 1, "text_card": 1, "model_type": "stt", "mimi_name": "mimi.safetensors", "tokenizer_name": "tok.model"}""");
            Assert.True(importer.CanOpen(folder));
            Assert.True(importer.CanOpen(Path.Combine(folder, "model.safetensors")));
            Assert.False(importer.CanOpen(Path.Combine(folder, "mimi.safetensors")));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Fact]
    public void Imports_as_a_speech_recognition_model()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: false), TtsModels.MoshiStt);
        Assert.Equal(ModelKinds.SpeechRecognition, model.Description.Kind);
        Assert.False(model.Description.TryGetComponent(MoshiAdapter.DepthRole, out _));
        using var recognizer = Assert.IsType<MoshiSpeechRecognizer>(TtsModels.Recognizer(model));
        Assert.Equal(24000, recognizer.SampleRate);
        Assert.Equal(Meta().GetProperty("prefix_frames").GetInt32(), recognizer.PrefixFrames);
        Assert.Equal(Meta().GetProperty("suffix_frames").GetInt32(), recognizer.DelayFrames);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Mimi_codes_match_the_reference(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.MoshiStt);
        using var recognizer = (MoshiSpeechRecognizer)TtsModels.Recognizer(model);
        int frames = Meta().GetProperty("frames").GetInt32();
        var padded = Floats("padded.f32");
        Assert.Equal(padded, recognizer.Pad(Floats("input.f32")));
        var codes = recognizer.Encode(padded, TestContext.Current.CancellationToken);
        var whole = Frames("codes.i32", frames);
        var streamed = Frames("stream_codes.i32", frames);
        int differing = Enumerable.Range(0, frames).Count(f => !codes[f].SequenceEqual(whole[f]));
        int semantic = Enumerable.Range(0, frames).Count(f => codes[f][0] != streamed[f][0]);
        int streamDiffering = Enumerable.Range(0, frames).Count(f => !codes[f].SequenceEqual(streamed[f]));
        ParityReport.Write($"Moshi STT Mimi {(gpu ? "gpu" : "cpu")}: {differing} of {frames} frames with other codes than the whole-recording encode, "
            + $"{streamDiffering} than the streaming one ({semantic} semantic codes)");

        // The 32-codebook codes flip in the deepest acoustic codebooks at near ties (the package's own streaming and whole encodes differ in a few frames).
        Assert.True(differing <= frames / 20, $"{differing} frames with other codes");
        Assert.Equal(0, semantic);
    }

    /// <summary>Along the reference's tokens, the inputs are the reference's, and the text choices agree with its unless its own margin is small.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Lm_matches_the_reference_teacher_forced(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.MoshiStt);
        using var recognizer = (MoshiSpeechRecognizer)TtsModels.Recognizer(model);
        var meta = Meta();
        int steps = meta.GetProperty("steps").GetInt32();
        int streams = meta.GetProperty("streams").GetInt32();
        int textCard = meta.GetProperty("text_card").GetInt32();
        var codes = Frames("stream_codes.i32", meta.GetProperty("frames").GetInt32());
        var inputs = Ints("lm_inputs.i32");
        var tokens = Ints("lm_text_tokens.i32");
        var textLogits = Floats("lm_text_logits.f32");
        var hiddens = Floats("lm_hidden.f32");
        int step = 0;
        int inputMismatches = 0;
        int textHard = 0;
        double worstText = 0;
        double hiddenError = 0;
        var output = recognizer.Run(codes, observe: (input, logits, hidden) =>
        {
            inputMismatches += input.SequenceEqual(inputs.AsSpan(step * streams, streams).ToArray()) ? 0 : 1;
            var expected = textLogits.AsSpan(step * textCard, textCard);
            var (top, margin) = Top2(expected);
            if (Sampler.ArgMax(logits) != top && margin > 0.05f)
            {
                textHard++;
            }

            worstText = Math.Max(worstText, Math.Abs(logits[top] - expected[top]));
            hiddenError = Math.Max(hiddenError, RelativeRms(hidden, hiddens.AsSpan(step * hidden.Length, hidden.Length)));
            step++;
        }, force: tokens, cancellationToken: TestContext.Current.CancellationToken);
        ParityReport.Write($"Moshi STT LM {(gpu ? "gpu" : "cpu")}: teacher forced over {steps} steps, input mismatches {inputMismatches}, text disagreements {textHard}, "
            + $"worst top text logit error {worstText:E2}, temporal output relative RMS {hiddenError:E2}");
        Assert.Equal(steps, step);
        Assert.Equal(tokens, output);
        Assert.Equal(0, inputMismatches);
        Assert.Equal(0, textHard);
        Assert.True(worstText < 0.25, $"worst top text logit error {worstText:E2}");
        Assert.True(hiddenError < 2e-2, $"temporal output relative RMS {hiddenError:E2}");
    }

    /// <summary>The words and times of the reference's tokens are the script's; the transcription of the clip gives the reference's text and words.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Transcription_matches_the_reference(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.MoshiStt);
        using var recognizer = (MoshiSpeechRecognizer)TtsModels.Recognizer(model);
        var meta = Meta();
        var expectedWords = meta.GetProperty("words").EnumerateArray()
            .Select(w => (Text: w.GetProperty("text").GetString()!, Start: w.GetProperty("start").GetDouble(), End: w.GetProperty("end").GetDouble())).ToList();
        void AssertWords(IReadOnlyList<WordTiming> words)
        {
            Assert.Equal(expectedWords.Select(w => w.Text), words.Select(w => w.Text));
            for (int i = 0; i < words.Count; i++)
            {
                Assert.Equal(expectedWords[i].Start, words[i].Start.TotalSeconds, 1e-6);
                Assert.Equal(expectedWords[i].End, words[i].End.TotalSeconds, 1e-6);
            }
        }

        AssertWords(recognizer.Words(Ints("lm_text_tokens.i32")));
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var result = await recognizer.TranscribeAsync(new AudioBuffer(Floats("input.f32"), 24000), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        ParityReport.Write($"Moshi STT {(gpu ? "gpu" : "cpu")}: '{result.Text}' (reference '{meta.GetProperty("text").GetString()}'), "
            + $"{watch.Elapsed.TotalMilliseconds / meta.GetProperty("frames").GetInt32():F1} ms per 80 ms frame (first run: compiles included)");
        Assert.Equal(meta.GetProperty("text").GetString(), result.Text);
        var segment = Assert.Single(result.Segments);
        AssertWords(segment.Words);
    }

    /// <summary>
    /// Live transcription (audio arriving in 250 ms buffers at four times real time) steps the frames as they come and gives the whole recording's words and times; the first words are final
    /// while the audio still runs. The source never runs more than two buffers ahead of the frames the recognizer stepped (paced by its passes, not by wall-clock time alone, as
    /// <c>LiveTranscriptionRealTests</c>): kyutai/stt-2.6b-en on a loaded CPU steps slower than real time, and a source that delivered everything first leaves no final before the end (#931).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Live_transcription_gives_the_recordings_words(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.MoshiStt);
        using var recognizer = (MoshiSpeechRecognizer)TtsModels.Recognizer(model);
        var samples = Floats("input.f32");
        var whole = await recognizer.TranscribeAsync(new AudioBuffer(samples, 24000), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(240) } };
        var updates = new List<SpeechRecognitionUpdate>();
        long steppedFrames = 0;
        recognizer.ObserveLiveStep = (count, _) => Interlocked.Add(ref steppedFrames, count);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        try
        {
            await foreach (var update in recognizer.TranscribeLiveAsync(Chunks(samples, 6000, () => Interlocked.Read(ref steppedFrames) * 1920),
                options, TestContext.Current.CancellationToken))
            {
                updates.Add(update);
            }
        }
        finally
        {
            recognizer.ObserveLiveStep = null;
        }

        var finals = updates.Where(u => u.Kind == SpeechRecognitionUpdateKind.Final).ToList();
        var words = finals.SelectMany(f => f.Words).ToList();
        var expected = whole.Segments.SelectMany(s => s.Words).ToList();
        var duration = TimeSpan.FromSeconds(samples.Length / 24000.0);
        ParityReport.Write($"Moshi STT live {(gpu ? "gpu" : "cpu")}: {finals.Count} final / {updates.Count - finals.Count} partial updates, "
            + $"{finals.Count(f => f.Received < duration)} final before the audio ended, first final at {finals.FirstOrDefault()?.Received.TotalSeconds:F2} s; "
            + $"{watch.Elapsed.TotalMilliseconds / (duration.TotalSeconds * 12.5):F1} ms per 80 ms frame");
        Assert.Equal(expected.Select(w => w.Text), words.Select(w => w.Text));
        for (int i = 0; i < words.Count; i++)
        {
            Assert.Equal(expected[i].Start.TotalSeconds, words[i].Start.TotalSeconds, 1e-6);
            Assert.Equal(expected[i].End.TotalSeconds, words[i].End.TotalSeconds, 1e-6);
        }

        Assert.Equal(string.Join(" ", whole.Text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)), string.Concat(finals.Select(f => f.Text)));
        Assert.Contains(finals, f => f.Received < duration);
        Assert.Contains(updates, u => u.Kind == SpeechRecognitionUpdateKind.Partial && u.Text.Length > 0);
        Assert.Equal(SpeechRecognitionUpdateKind.Partial, updates[^1].Kind);
        Assert.Equal("", updates[^1].Text);

        static async IAsyncEnumerable<AudioBuffer> Chunks(float[] samples, int chunk, Func<long> stepped)
        {
            // At four times real time, like a source that runs ahead of the model now and then, but at most two buffers ahead of the stepped frames.
            for (int at = 0; at < samples.Length; at += chunk)
            {
                await Task.Delay(chunk * 1000 / 24000 / 4);
                while (stepped() < at - (2L * chunk))
                {
                    await Task.Delay(5);
                }

                yield return new AudioBuffer(samples.AsMemory(at, Math.Min(chunk, samples.Length - at)), 24000);
            }
        }
    }

    /// <summary>
    /// The codec's cost per live frame (#1429): the clip streamed at real time in one-frame updates, with the windowed encode (<c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>: each
    /// update re-encodes up to 128 frames of context) and with the streaming encoder (one frame per run). Both give the whole clip's words and times; the time per frame is
    /// the encode and the temporal step of each update (the recognizer's <c>ObserveLiveStep</c>), after a warm-up stream that compiles the graphs.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Live_transcription_codec_cost_per_frame(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.MoshiStt);
        using var recognizer = (MoshiSpeechRecognizer)TtsModels.Recognizer(model);
        var samples = Floats("input.f32");
        var whole = await recognizer.TranscribeAsync(new AudioBuffer(samples, 24000), new SpeechRecognitionOptions { Timestamps = TimestampGranularity.Word },
            TestContext.Current.CancellationToken);
        var expected = whole.Segments.SelectMany(s => s.Words).ToList();
        var options = new SpeechRecognitionOptions { Live = new LiveTranscriptionOptions { UpdateInterval = TimeSpan.FromMilliseconds(80), PartialResults = false } };

        async Task<(double PerFrame, int Updates, List<WordTiming> Words)> Run(bool windowed)
        {
            recognizer.WindowedCodec = windowed;
            try
            {
                await foreach (var _ in recognizer.TranscribeLiveAsync(Chunks(samples.AsMemory(0, 24000), paced: false), options, TestContext.Current.CancellationToken))
                {
                    // Compiles the graphs.
                }

                var time = TimeSpan.Zero;
                int frames = 0;
                int steps = 0;
                recognizer.ObserveLiveStep = (count, elapsed) =>
                {
                    frames += count;
                    steps++;
                    time += elapsed;
                };
                var words = new List<WordTiming>();
                await foreach (var update in recognizer.TranscribeLiveAsync(Chunks(samples, paced: true), options, TestContext.Current.CancellationToken))
                {
                    words.AddRange(update.Words);
                }

                recognizer.ObserveLiveStep = null;
                return (time.TotalMilliseconds / frames, steps, words);
            }
            finally
            {
                recognizer.WindowedCodec = null;
            }
        }

        var windowed = await Run(windowed: true);
        var streamed = await Run(windowed: false);
        ParityReport.Write($"Moshi STT live codec {(gpu ? "gpu" : "cpu")}: windowed {windowed.PerFrame:F1} ms per frame ({windowed.Updates} updates), streaming "
            + $"{streamed.PerFrame:F1} ms per frame ({streamed.Updates} updates)");
        foreach (var words in new[] { windowed.Words, streamed.Words })
        {
            Assert.Equal(expected.Select(w => w.Text), words.Select(w => w.Text));
            for (int i = 0; i < words.Count; i++)
            {
                Assert.Equal(expected[i].Start.TotalSeconds, words[i].Start.TotalSeconds, 1e-6);
                Assert.Equal(expected[i].End.TotalSeconds, words[i].End.TotalSeconds, 1e-6);
            }
        }

        static async IAsyncEnumerable<AudioBuffer> Chunks(ReadOnlyMemory<float> samples, bool paced)
        {
            // One 80 ms frame per buffer, at real time when paced.
            for (int at = 0; at < samples.Length; at += 1920)
            {
                if (paced)
                {
                    await Task.Delay(80);
                }
                else
                {
                    await Task.Yield();
                }

                yield return new AudioBuffer(samples.Slice(at, Math.Min(1920, samples.Length - at)), 24000);
            }
        }
    }
}
