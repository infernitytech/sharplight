using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// MiniCPM-o 4.5's token2wav voices taken from a recording (<see cref="MiniCpmoToken2WavCloning"/>) against openbmb's minicpmo-utils 1.0.7 (reference
/// tensors from <c>tools/make_minicpmo_token2wav_voice_reference.py</c>, float32 on the CPU, for openbmb's <c>HT_ref_audio.wav</c>): the prompt parts of
/// <c>Token2wav._prepare_prompt</c> (S3 tokens, CAM++ x-vector, prompt mel), the cache of <c>flow.setup_cache</c> for the reference's parts and noise,
/// the #781 tokens decoded after the new voice, and a voice taken from another recording end to end (transcribed by whisper.cpp base.en when present).
/// </summary>
public class MiniCpmoToken2WavVoiceTests
{
    private const int Hidden = 512;
    private const int Heads = 8;
    private const int Width = 128;
    private static readonly string s_root = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "gguf", "MiniCPM-o-4_5");

    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-gguf");

    private static string Assets => Path.Combine(Path.GetDirectoryName(Path.GetFullPath(Model).TrimEnd(Path.DirectorySeparatorChar))!, "token2wav");

    private static string Reference => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W_VOICE_REF") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-voice-ref");

    private static string DecodeReference => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO_T2W_REF") is { Length: > 0 } path ? path : Path.Combine(s_root, "token2wav-ref");

    private static string Whisper => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static int[] Ints(string folder, string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(folder, name + ".bin"))).ToArray();

    private static void RequireAll() => TtsModels.Require(Path.Combine(Model, "prompt_cache.gguf"), Path.Combine(Assets, "campplus.onnx"),
        Path.Combine(Assets, "speech_tokenizer_v2_25hz.onnx"), Path.Combine(Reference, "estimator_kv.bin"), Path.Combine(DecodeReference, "tokens.bin"));

    private static MiniCpmoToken2Wav Codec(TaskModel model)
        => Assert.IsType<MiniCpmoToken2Wav>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(model));

    [Fact]
    public void Importer_adds_the_cloning_encoders()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        Assert.True(codec.SupportsCloning);
        Assert.True(model.Description.TryGetComponent(S3SpeechEncoders.SpeechTokenizerRole, out _));
        Assert.True(model.Description.TryGetComponent(S3SpeechEncoders.SpeakerEncoderRole, out _));
    }

    /// <summary><c>_prepare_prompt</c>: the S3 tokens, the CAM++ x-vector and the 24 kHz prompt mel (our resampler stands in for torchaudio's).</summary>
    [Fact]
    public void Prompt_parts_match_the_reference()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var recording = WavFile.Read(Path.Combine(Assets, "HT_ref_audio.wav"));
        var (tokens, xvector, mel) = codec.PreparePrompt(recording, TestContext.Current.CancellationToken);
        var referenceTokens = Ints(Reference, "prompt_tokens");
        Assert.Equal(referenceTokens.Length, tokens.Length);
        int same = tokens.Zip(referenceTokens).Count(p => p.First == p.Second);
        double xvectorError = RelativeError(Floats("xvector"), xvector);
        double melError = RelativeError(Floats("prompt_mel"), mel);
        ParityReport.Write($"MiniCPM-o token2wav voice prompt: {same}/{tokens.Length} S3 tokens equal, x-vector relative RMS error {xvectorError:E2}, prompt mel {melError:E2}");
        Assert.True(same >= tokens.Length - 3, $"{same}/{tokens.Length} S3 tokens equal");
        Assert.True(xvectorError < 1e-3, $"x-vector relative RMS error {xvectorError:E2}");
        Assert.True(melError < 2e-2, $"prompt mel relative RMS error {melError:E2}");
    }

    /// <summary>
    /// <c>flow.setup_cache</c> for the reference's tokens, x-vector, mel and noise: the encoder's mean over the prompt, the prompt pass's mel, and every
    /// part of the cache in <c>prompt_cache.gguf</c>'s layout; then the #781 tokens decoded after the voice (one last chunk, the reference noise).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Voice_cache_matches_the_reference(bool gpu)
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var codec = Codec(model);
        var tokens = Ints(Reference, "prompt_tokens");
        var (mu, promptMel) = codec.CreateVoice("ht", tokens, Floats("xvector"), Floats("prompt_mel"), Floats("prompt_noise"), TestContext.Current.CancellationToken);
        Assert.Contains("ht", codec.Voices);
        var voice = codec.VoiceCache("ht");
        int prompt = tokens.Length;
        int frames = 2 * prompt;
        int steps = codec.FlowSteps;
        const int blocks = 16;

        // The reference layout: conformer [10, heads, 2P, 128] (token-rate layers hold their P rows twice), estimator [2, steps · blocks · heads, 2P, 128].
        var conformerKv = new float[10 * Heads * frames * Width];
        for (int l = 0; l < 10; l++)
        {
            var cache = voice.LayerCache(l);
            int rows = l < 6 ? prompt : frames;
            for (int h = 0; h < Heads; h++)
            {
                for (int r = 0; r < frames; r++)
                {
                    int source = r % rows;
                    cache.AsSpan(((source * Heads) + h) * Width, Width).CopyTo(conformerKv.AsSpan(((((l * Heads) + h) * frames) + r) * Width));
                }
            }
        }

        var estimatorKv = new float[2 * steps * blocks * Heads * frames * Width];
        var estimatorConv = new float[2 * steps * blocks * 4 * Hidden];
        for (int batch = 0; batch < 2; batch++)
        {
            for (int step = 0; step < steps; step++)
            {
                for (int block = 0; block < blocks; block++)
                {
                    int index = (((batch * steps) + step) * blocks) + block;
                    var kv = new float[frames * Heads * Width];
                    var conv = voice.ReadBlockCache(batch, step, block, kv);
                    conv.CopyTo(estimatorConv, index * conv.Length);
                    for (int h = 0; h < Heads; h++)
                    {
                        for (int r = 0; r < frames; r++)
                        {
                            kv.AsSpan(((r * Heads) + h) * Width, Width).CopyTo(estimatorKv.AsSpan(((((index * Heads) + h) * frames) + r) * Width));
                        }
                    }
                }
            }
        }

        var conformerConv = voice.LookaheadCache.Concat(voice.UpsampleCache).ToArray();
        (string Name, double Error)[] errors =
        [
            ("prompt mu", RelativeError(Floats("prompt_mu"), mu)),
            ("prompt mel", RelativeError(Floats("prompt_feat"), promptMel)),
            ("conformer cnn", RelativeError(Floats("conformer_cnn"), conformerConv)),
            ("conformer kv", RelativeError(Floats("conformer_kv"), conformerKv)),
            ("estimator cnn", RelativeError(Floats("estimator_cnn"), estimatorConv)),
            ("estimator kv", RelativeError(Floats("estimator_kv"), estimatorKv)),
        ];

        var decodeTokens = Ints(DecodeReference, "tokens");
        var decodeMel = codec.MelChunk(codec.OpenStream("ht"), decodeTokens, true, Floats("decode_noise"), TestContext.Current.CancellationToken);
        double decodeError = RelativeError(Floats("decode_mel"), decodeMel);
        ParityReport.Write($"MiniCPM-o token2wav voice cache {Provider(gpu)}: {string.Join(", ", errors.Select(e => $"{e.Name} {e.Error:E2}"))}; mel decoded after the voice {decodeError:E2}");
        double tolerance = gpu ? 1e-3 : 1e-4;
        foreach (var (name, error) in errors)
        {
            Assert.True(error < tolerance, $"{name} relative RMS error {error:E2}");
        }

        Assert.True(decodeError < tolerance, $"mel decoded after the voice: relative RMS error {decodeError:E2}");
    }

    /// <summary>A voice from another recording (openbmb's <c>system_ref_audio_2.wav</c>), then the #781 tokens in it: intelligible speech.</summary>
    [Fact]
    public async Task Speaks_in_a_voice_from_a_recording()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        var recording = WavFile.Read(Path.Combine(Assets, "system_ref_audio_2.wav"));
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        codec.CreateVoice("system2", recording, TestContext.Current.CancellationToken);
        var setup = stopwatch.Elapsed;
        var tokens = Ints(DecodeReference, "tokens");
        var audio = codec.Decode(tokens, "system2", TestContext.Current.CancellationToken);
        ParityReport.Write($"MiniCPM-o token2wav voice from {recording.Samples.Length / (double)recording.SampleRate:F1} s of audio: set up in {setup.TotalSeconds:F1} s, "
            + $"{audio.Samples.Length / (double)audio.SampleRate:F2} s decoded in {(stopwatch.Elapsed - setup).TotalSeconds:F1} s (CPU, cold)");
        Assert.Equal(tokens.Length * 960, audio.Samples.Length);
        Assert.Contains(audio.Samples.ToArray(), v => MathF.Abs(v) > 0.05f);
        var codes = await codec.EncodeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(1, codes.Codebooks);
        Assert.InRange(codes.Frames, tokens.Length - 2, tokens.Length + 2);
        if (!File.Exists(Whisper))
        {
            return;
        }

        using var whisper = TtsModels.Load(TtsModels.Open(false), Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(audio, null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"MiniCPM-o token2wav voice from a recording: whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains("what your country can do for you", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void A_built_in_voice_name_or_a_short_prompt_is_rejected()
    {
        RequireAll();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var codec = Codec(model);
        Assert.Throws<ArgumentException>(() => codec.CreateVoice(MiniCpmoToken2Wav.DefaultVoice, [1, 2, 3], new float[192], new float[6 * 80], cancellationToken: TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentException>(() => codec.CreateVoice("short", [1], new float[192], new float[2 * 80], cancellationToken: TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentException>(() => codec.CreateVoice("mismatch", [1, 2, 3], new float[192], new float[5 * 80], cancellationToken: TestContext.Current.CancellationToken));
    }

    private static string Provider(bool gpu) => gpu ? "gpu" : "cpu";

    private static double RelativeError(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double error = 0;
        double energy = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            double d = actual[i] - reference[i];
            error += d * d;
            energy += (double)reference[i] * reference[i];
        }

        return Math.Sqrt(error / Math.Max(energy, 1e-30));
    }
}
