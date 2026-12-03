using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// MiniCPM-o 4.5's token2wav (openbmb's <c>token2wav-gguf/</c> set, built-in voice) against openbmb's minicpmo-utils 1.0.7 (reference tensors from
/// <c>tools/make_minicpmo_token2wav_reference.py</c>, float32 on the CPU, the S3 tokens of jfk.wav decoded as one last chunk): the encoder's mean,
/// the first Euler step's guided pair, the flow's mel for the reference noise, HiFT's F0 and waveform for the reference mel and source noise, and
/// the whole decode through the task client (transcribed by whisper.cpp base.en when present); and the same tokens streamed as MiniCPM-o streams them
/// (<c>stream/</c>: chunks of 25 tokens plus 3 pre-lookahead tokens, the rest as the last chunk; each chunk's mel, cache lengths after the trims, and
/// audio with HiFT's overlap and cross-fade).
/// </summary>
public class MiniCpmoToken2WavTests
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "MiniCPM-o-4_5");

    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-gguf");

    private static string Reference => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W_REF") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-ref");

    private static string Whisper => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static float[] StreamFloats(int chunk, string name) => Floats(Path.Combine("stream", $"chunk{chunk}_{name}"));

    private static void RequireStream() => TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"), Path.Combine(Reference, "stream", "stream.json"));

    private static void RequireAll() => TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"), Path.Combine(Reference, "audio.bin"));

    private static MiniCpmoToken2Wav Codec(TaskModel model)
        => Assert.IsType<MiniCpmoToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model));

    [Fact]
    public void Importer_opens_the_set_with_the_default_voice()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Path.Combine(Model, "encoder.gguf"));
        using var codec = Codec(model);
        Assert.Equal(MiniCpmoToken2WavAdapter.Architecture, model.Definition.Architecture);
        Assert.Equal(24000, codec.SampleRate);
        Assert.Equal(960, codec.SamplesPerFrame);
        Assert.Equal(6561, codec.CodebookSize);
        Assert.Equal(5, codec.FlowSteps);
        Assert.Contains(MiniCpmoToken2Wav.DefaultVoice, codec.Voices);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Encoder_mean_matches_the_reference(bool gpu)
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var (mu, _) = codec.Encode(Ints("tokens"), cancellationToken: TestContext.Current.CancellationToken);
        var reference = Floats("mu");
        Assert.Equal(reference.Length, mu.Length);
        double error = RelativeError(reference, mu);
        ParityReport.Write($"MiniCPM-o token2wav encoder {Provider(gpu)}: mu relative RMS error {error:E2}");
        Assert.True(error < 1e-4, $"mu relative RMS error {error:E2}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void First_flow_step_matches_the_reference(bool gpu)
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var mu = Floats("mu");
        var (_, speaker) = codec.Encode(Ints("tokens"), cancellationToken: TestContext.Current.CancellationToken);
        var noise = Floats("noise");
        var conditioned = codec.Velocity(0, true, noise, mu, speaker, 0f, cancellationToken: TestContext.Current.CancellationToken);
        var unconditioned = codec.Velocity(0, false, noise, new float[mu.Length], new float[speaker.Length], 0f, cancellationToken: TestContext.Current.CancellationToken);
        double error = RelativeError(Floats("velocity0"), conditioned);
        double uncondError = RelativeError(Floats("velocity0_uncond"), unconditioned);
        ParityReport.Write($"MiniCPM-o token2wav estimator {Provider(gpu)}: step 0 velocity relative RMS error {error:E2} (unconditional {uncondError:E2})");
        Assert.True(error < 1e-4, $"conditional velocity relative RMS error {error:E2}");
        Assert.True(uncondError < 1e-4, $"unconditional velocity relative RMS error {uncondError:E2}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Flow_mel_matches_the_reference(bool gpu)
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var mel = codec.Mel(Ints("tokens"), noise: Floats("noise"), cancellationToken: TestContext.Current.CancellationToken);
        var reference = Floats("mel");
        Assert.Equal(reference.Length, mel.Length);
        double error = RelativeError(reference, mel);
        ParityReport.Write($"MiniCPM-o token2wav flow {Provider(gpu)}: mel relative RMS error {error:E2}");
        Assert.True(error < 1e-3, $"mel relative RMS error {error:E2}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Vocoder_matches_the_reference(bool gpu)
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var (samples, f0) = codec.Vocode(Floats("mel"), Floats("source_noise"), TestContext.Current.CancellationToken);
        var reference = Floats("audio");
        Assert.Equal(reference.Length, samples.Length);
        double f0Error = RelativeError(Floats("f0"), f0);
        double error = RelativeError(reference, samples);
        ParityReport.Write($"MiniCPM-o token2wav HiFT {Provider(gpu)}: F0 relative RMS error {f0Error:E2}, waveform {error:E2}");
        Assert.True(f0Error < 1e-4, $"F0 relative RMS error {f0Error:E2}");
        Assert.True(error < 1e-2, $"waveform relative RMS error {error:E2}");
    }

    /// <summary>The whole decode through the task client: 0.04 s of audio per token, intelligible (whisper.cpp base.en hears the recording's words).</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Decodes_speech_tokens_end_to_end(bool gpu)
    {
        RequireAll();
        var tokens = Ints("tokens");
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model);
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        var audio = await codec.DecodeAsync(new CodecCodes(1, tokens.Length, tokens), TestContext.Current.CancellationToken);
        double seconds = audio.Samples.Length / (double)audio.SampleRate;
        ParityReport.Write($"MiniCPM-o token2wav end to end {Provider(gpu)}: {seconds:F2} s of audio in {stopwatch.Elapsed.TotalSeconds:F2} s (cold)");
        Assert.Equal(24000, audio.SampleRate);
        Assert.Equal(tokens.Length * 960, audio.Samples.Length);
        Assert.Contains(audio.Samples.ToArray(), v => MathF.Abs(v) > 0.05f);
        if (!File.Exists(Whisper))
        {
            return;
        }

        using var whisper = TtsModels.Load(TtsModels.Open(false), Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(audio, null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"MiniCPM-o token2wav end to end {Provider(gpu)}: whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains("what your country can do for you", text, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// The chunks of a stream one by one against the reference: each chunk's mel for the reference noise (after the cache the earlier chunks left, so
    /// the cache outputs, the pre-lookahead and the trims all count), the cache lengths after the trims, and each chunk's audio for the reference
    /// source noise (the cached mel frames vocoded again, the cached source, the cross-fade and the held-back tail).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Streamed_chunks_match_the_reference(bool gpu)
    {
        RequireStream();
        using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(Reference, "stream", "stream.json")));
        var chunks = json.RootElement.GetProperty("chunks").EnumerateArray().ToArray();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var stream = codec.OpenStream();
        double worstMel = 0;
        double worstAudio = 0;
        bool trimmed = false;
        for (int i = 0; i < chunks.Length; i++)
        {
            bool last = chunks[i].GetProperty("last").GetBoolean();
            var tokens = MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, "stream", $"chunk{i}_tokens.bin"))).ToArray();
            int before = stream.EstimatorFrames;
            var mel = codec.MelChunk(stream, tokens, last, StreamFloats(i, "noise"), TestContext.Current.CancellationToken);
            var referenceMel = StreamFloats(i, "mel");
            Assert.Equal(referenceMel.Length, mel.Length);
            double melError = RelativeError(referenceMel, mel);
            if (!last)
            {
                Assert.Equal(chunks[i].GetProperty("estimator_cache").GetInt32(), stream.EstimatorFrames);
                Assert.Equal(chunks[i].GetProperty("conformer_cache").GetInt32(), 2 * stream.ConformerTokens);
                trimmed |= stream.EstimatorFrames < before + (mel.Length / 80);
            }

            var audio = codec.VocodeChunk(stream, mel, last, StreamFloats(i, "source_noise"), TestContext.Current.CancellationToken);
            var referenceAudio = StreamFloats(i, "audio");
            Assert.Equal(referenceAudio.Length, audio.Length);
            double audioError = RelativeError(referenceAudio, audio);
            ParityReport.Write($"MiniCPM-o token2wav stream {Provider(gpu)} chunk {i}{(last ? " (last)" : "")}: mel relative RMS error {melError:E2}, audio {audioError:E2}");
            worstMel = Math.Max(worstMel, melError);
            worstAudio = Math.Max(worstAudio, audioError);
        }

        Assert.True(trimmed, "the reference stream never trimmed its caches");
        Assert.True(stream.Finished);
        Assert.True(worstMel < 1e-3, $"worst chunk mel relative RMS error {worstMel:E2}");
        Assert.True(worstAudio < 2e-2, $"worst chunk audio relative RMS error {worstAudio:E2}");
    }

    /// <summary>Streaming through <see cref="MiniCpmoToken2Wav.DecodeStreamingAsync(IAsyncEnumerable{int}, string, CancellationToken)"/>: one second per chunk, 160 ms of lead-in, intelligible.</summary>
    [Fact]
    public async Task Streams_speech_tokens_end_to_end()
    {
        RequireAll();
        var tokens = Ints("tokens");
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var chunks = new List<float[]>();
        await foreach (var chunk in codec.DecodeStreamingAsync(tokens.ToAsyncEnumerable(), cancellationToken: TestContext.Current.CancellationToken))
        {
            chunks.Add(chunk.Samples.ToArray());
        }

        int full = MiniCpmoToken2Wav.ChunkTokens * codec.SamplesPerFrame;
        Assert.Equal((tokens.Length - codec.LookaheadTokens) / MiniCpmoToken2Wav.ChunkTokens + 1, chunks.Count);
        Assert.All(chunks.SkipLast(1), c => Assert.Equal(full, c.Length));
        var samples = chunks.SelectMany(c => c).ToArray();
        Assert.Equal((tokens.Length * codec.SamplesPerFrame) + (MiniCpmoToken2Wav.VocoderOverlapFrames * codec.SamplesPerFrame / 2), samples.Length);
        Assert.Contains(samples, v => MathF.Abs(v) > 0.05f);
        if (!File.Exists(Whisper))
        {
            return;
        }

        using var whisper = TtsModels.Load(TtsModels.Open(false), Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(new AudioBuffer(samples, codec.SampleRate), null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"MiniCPM-o token2wav streamed: whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains("what your country can do for you", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void A_chunk_without_its_lookahead_or_after_the_last_one_is_rejected()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var stream = codec.OpenStream();
        Assert.Throws<ArgumentException>(() => codec.MelChunk(stream, [1, 2, 3], false, cancellationToken: TestContext.Current.CancellationToken));
        codec.MelChunk(stream, [1, 2, 3], true, cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(stream.Finished);
        Assert.Throws<InvalidOperationException>(() => codec.MelChunk(stream, [1], true, cancellationToken: TestContext.Current.CancellationToken));
    }

    private static string Provider(bool gpu) => gpu ? "gpu" : "cpu";

    private static double RelativeError(float[] reference, float[] actual)
    {
        double error = 0;
        double energy = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double d = actual[i] - reference[i];
            error += d * d;
            energy += (double)reference[i] * reference[i];
        }

        return Math.Sqrt(error / energy);
    }
}
