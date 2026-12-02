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
/// the whole decode through the task client (transcribed by whisper.cpp base.en when present).
/// </summary>
public class MiniCpmoToken2WavTests
{
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "MiniCPM-o-4_5");

    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-gguf");

    private static string Reference => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W_REF") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-ref");

    private static string Whisper => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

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
        var (mu, _) = codec.Encode(Ints("tokens"));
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
        var (_, speaker) = codec.Encode(Ints("tokens"));
        var noise = Floats("noise");
        var conditioned = codec.Velocity(0, true, noise, mu, speaker, 0f);
        var unconditioned = codec.Velocity(0, false, noise, new float[mu.Length], new float[speaker.Length], 0f);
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
        var mel = codec.Mel(Ints("tokens"), noise: Floats("noise"));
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
        var (samples, f0) = codec.Vocode(Floats("mel"), Floats("source_noise"));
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
