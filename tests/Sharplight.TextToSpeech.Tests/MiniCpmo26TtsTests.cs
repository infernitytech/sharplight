using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// MiniCPM-o 2.6's speech output (#995): the ChatTTS decoder of the checkpoint's <c>tts.*</c> tensors with the release's Vocos, against openbmb's remote code
/// (<c>MiniCPMO._generate_mel_spec</c>, <c>ConditionalChatTTS</c>, <c>DVAE</c>, Vocos; float32 on the CPU, <c>tools/make_minicpmo26_tts_reference.py</c>) for a
/// fixed input: a sentence and a seeded speaker row. Assets in <c>~/models/tts/MiniCPM-o-2_6-tts</c> (docs/model-support.md): <c>config.json</c>, the
/// <c>tts.*</c> safetensors, <c>assets/Vocos.pt</c>, <c>assets/chattts_tokenizer/</c> and <c>reference/</c>.
/// </summary>
public class MiniCpmo26TtsTests
{
    private static string Model => Environment.GetEnvironmentVariable("SHARPLIGHT_MINICPMO26_TTS") is { Length: > 0 } path ? path
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "tts", "MiniCPM-o-2_6-tts");

    private static string Reference => Path.Combine(Model, "reference");

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name + ".bin"))).ToArray();

    private static System.Text.Json.JsonElement Info => System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "tts.json"))).RootElement;

    private static void RequireReference() => TtsModels.Require(Path.Combine(Model, "model.safetensors"), Path.Combine(Reference, "audio.bin"));

    private static MiniCpmoChatTts Decoder(TaskModel model)
        => Assert.IsType<MiniCpmoChatTts>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<MiniCpmoChatTts>(model));

    // The condition's ids: the reference's full sequence without the padding and the audio start.
    private static int[] PromptIds() => Ints("text_ids")[..(Info.GetProperty("text_tokens").GetInt32() + 3)];

    [Fact]
    public void Importer_maps_the_tts_folder_and_tokenizes_like_the_reference()
    {
        RequireReference();
        using var model = TtsModels.Load(TtsModels.Open(false), Model);
        using var tts = Decoder(model);
        Assert.Equal(MiniCpmoChatTtsAdapter.Architecture, model.Definition.Architecture);
        Assert.Equal(ModelKinds.SpeechSynthesis, model.Description.Kind);
        Assert.Equal((768, 3584, 4, 626, 100, 24000), (tts.Width, tts.LlmHiddenSize, tts.Codebooks, tts.CodeCount, tts.MelBins, tts.SampleRate));
        var head = model.Definition.Weights["chattts.head.weight"];
        Assert.Equal([4L * 626, 768L], head.Shape.Dims.Select(d => d.Fixed));
        Assert.Equal(8, model.Definition.Weights.Keys.Count(k => k.StartsWith("vocoder.backbone.convnext.", StringComparison.Ordinal) && k.EndsWith(".gamma", StringComparison.Ordinal)));
        Assert.DoesNotContain(model.Definition.Weights.Keys, k => k.Contains("dvae.encoder", StringComparison.Ordinal));
        Assert.Equal(PromptIds(), tts.Prompt(Info.GetProperty("text").GetString()!));
    }

    /// <summary>
    /// Teacher-forced on the reference's codes, every step's logits (the audio start step and the first 63 code steps: text revealed in two chunks) match; the
    /// greedy codes equal the reference's (its draw replaced by the arg max), including where the end code comes. With the default f16 KV cache the CPU
    /// logits are within 1e-3 (measured 1.8e-4), with an f32 cache within 1e-5.
    /// </summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void Logits_and_greedy_codes_match_the_reference(bool gpu, bool f32Cache)
    {
        RequireReference();
        var options = new TaskLoadOptions { ModelPath = Model, Devices = [TtsModels.Open(gpu)] };
        if (f32Cache)
        {
            options.KvCacheType = Sharplight.Tensors.DataType.F32;
        }

        using var model = TaskModel.Load(TtsModels.Services.GetRequiredService<ModelLoader>(), options, TestContext.Current.CancellationToken);
        using var tts = Decoder(model);
        var ids = PromptIds();
        var speaker = Floats("speaker");
        var reference = Ints("codes");
        var logits = Floats("logits");
        int steps = Info.GetProperty("logit_steps").GetInt32();
        int width = tts.Codebooks * tts.CodeCount;
        var observed = new List<float[]>();
        tts.Codes(ids, speaker, observe: observed.Add, forced: reference[..((steps - 1) * tts.Codebooks)], cancellationToken: TestContext.Current.CancellationToken);
        Assert.True(observed.Count >= steps - 1);
        double worst = 0;
        for (int s = 0; s < steps - 1; s++)
        {
            worst = Math.Max(worst, RelativeError(logits.AsSpan(s * width, width).ToArray(), observed[s]));
        }

        var greedy = tts.Codes(ids, speaker, tts.DefaultSampling with { Greedy = true }, cancellationToken: TestContext.Current.CancellationToken);
        int same = 0;
        while (same < Math.Min(greedy.Length, reference.Length) && greedy[same] == reference[same])
        {
            same++;
        }

        ParityReport.Write($"MiniCPM-o 2.6 TTS {(gpu ? "gpu" : "cpu")} ({(f32Cache ? "f32" : "f16")} KV cache): logits of {steps - 1} teacher-forced steps, worst relative RMS error {worst:E2}; "
            + $"greedy codes equal for {same / tts.Codebooks} of {reference.Length / tts.Codebooks} steps ({greedy.Length / tts.Codebooks} generated)");
        Assert.True(worst < (gpu ? 1e-2 : f32Cache ? 1e-5 : 1e-3), $"logits relative RMS error {worst:E2}");
        if (!gpu)
        {
            Assert.Equal(reference, greedy);
        }
    }

    /// <summary>The DVAE's mel spectrogram of the reference codes, and Vocos' waveform of the reference mel, match the remote code.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Mel_and_audio_match_the_reference(bool gpu)
    {
        RequireReference();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var tts = Decoder(model);
        var codes = Ints("codes");
        var mel = tts.Mel(codes, TestContext.Current.CancellationToken);
        int frames = mel.Length / tts.MelBins;
        Assert.Equal(Info.GetProperty("mel_frames").GetInt32(), frames);
        var referenceMel = Floats("mel");   // [bins, frames]
        var transposed = new float[referenceMel.Length];
        for (int b = 0; b < tts.MelBins; b++)
        {
            for (int f = 0; f < frames; f++)
            {
                transposed[(f * tts.MelBins) + b] = referenceMel[(b * frames) + f];
            }
        }

        double melError = RelativeError(transposed, mel);
        var audio = tts.Vocode(transposed, TestContext.Current.CancellationToken);
        double audioError = RelativeError(Floats("audio"), audio);
        var chain = tts.Vocode(mel, TestContext.Current.CancellationToken);
        double chainError = RelativeError(Floats("audio"), chain);
        ParityReport.Write($"MiniCPM-o 2.6 TTS {(gpu ? "gpu" : "cpu")}: mel relative RMS error {melError:E2} ({frames} frames), Vocos audio {audioError:E2}, codes to audio {chainError:E2}");
        double tolerance = gpu ? 1e-2 : 1e-4;
        Assert.True(melError < tolerance, $"mel relative RMS error {melError:E2}");
        Assert.True(audioError < tolerance, $"audio relative RMS error {audioError:E2}");
        Assert.True(chainError < tolerance * 2, $"codes to audio relative RMS error {chainError:E2}");
    }

    /// <summary>
    /// Text to audio on the engine alone (the prompt, greedy codes for the seeded speaker row, DVAE and Vocos), heard by whisper.cpp base.en. The speaker row is
    /// not a real LLM's (no MiniCPM-o 2.6 LLM in the test assets), so this checks the chain, not the voice.
    /// </summary>
    [Fact]
    public async Task Speaks_the_sentence_end_to_end()
    {
        RequireReference();
        string whisperPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");
        TtsModels.Require(whisperPath);
        var slot = TtsModels.Open(false);
        float[] audio;
        int rate;
        using (var model = TtsModels.Load(slot, Model))
        using (var tts = Decoder(model))
        {
            audio = tts.Speak(Info.GetProperty("text").GetString()!, Floats("speaker"), tts.DefaultSampling with { Greedy = true }, TestContext.Current.CancellationToken);
            rate = tts.SampleRate;
        }

        using var whisper = TtsModels.Load(slot, whisperPath);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(new Sharplight.Audio.AudioBuffer(audio, rate), null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"MiniCPM-o 2.6 TTS end to end cpu: {audio.Length / (double)rate:F2} s; whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains("test", text, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("speech", text, StringComparison.OrdinalIgnoreCase);
    }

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

        return Math.Sqrt(error / energy);
    }
}
