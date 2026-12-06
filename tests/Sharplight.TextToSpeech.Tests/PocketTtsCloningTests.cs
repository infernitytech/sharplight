using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Package;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Pocket TTS voice cloning against the pocket-tts package 4.0.1 (CPU, f32; <c>tools/make_pocket_tts_reference.py</c> with a .wav voice: 10 s of a LibriSpeech reader): the
/// voice's speaker-projected latent frames of <c>get_state_for_audio_prompt</c>, and the flow language model's steps with that voice (teacher forced and free running). Two
/// checkpoints: <c>english_2026-01</c> (#739; b6369a24 with its Mimi encoder, 512-wide encoder output, no <c>bos_before_voice</c>, <see cref="TtsModels.PocketTtsCloning"/>,
/// case <c>clone</c>) and the current <c>english</c> = english_2026-10 (#1245; 32-wide encoder output, <c>bos_before_voice</c>, <see cref="TtsModels.PocketTtsCloningEnglish"/>,
/// case <c>clone-english</c>).
/// </summary>
public class PocketTtsCloningTests
{
    /// <summary>The checkpoints with a voice encoder: <c>english_2026-01</c> (#739) and the current <c>english</c> (#1245).</summary>
    public static TheoryData<string> Variants => ["english_2026-01", "english"];

    public static TheoryData<string, bool> VariantsOnDevices => new() { { "english_2026-01", false }, { "english_2026-01", true }, { "english", false }, { "english", true } };

    private static string ModelOf(string variant) => variant == "english" ? TtsModels.PocketTtsCloningEnglish : TtsModels.PocketTtsCloning;

    private static string CaseOf(string variant) => variant == "english" ? "clone-english" : "clone";

    private static string Reference(string variant, string name) => Path.Combine(TtsModels.PocketTtsReference, CaseOf(variant), name);

    private static float[] Floats(string variant, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Reference(variant, name + ".bin"))).ToArray();

    private static JsonElement Info(string variant) => JsonDocument.Parse(File.ReadAllText(Reference(variant, "info.json"))).RootElement;

    private static void RequireFiles(string variant) => TtsModels.Require(Path.Combine(ModelOf(variant), "model.safetensors"), Reference(variant, "info.json"));

    private static List<float[]> Rows(float[] values, int width) => [.. Enumerable.Range(0, values.Length / width).Select(r => values.AsSpan(r * width, width).ToArray())];

    private static AudioBuffer Recording(string variant) => new(Floats(variant, "voice_24k"), 24000);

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

    private static Func<float[]> NoiseOf(List<float[]> rows)
    {
        int next = 0;
        return () => rows[next++];
    }

    /// <summary>The recording's voice frames (end_on_pause, Mimi encoder, speaker projection) agree with the reference's <c>_encode_audio</c> output.</summary>
    [Theory]
    [MemberData(nameof(VariantsOnDevices))]
    public async Task Voice_frames_match_the_reference(string variant, bool gpu)
    {
        RequireFiles(variant);
        using var model = TtsModels.Load(TtsModels.Open(gpu), ModelOf(variant));
        using var synthesizer = TtsModels.Synthesizer(model);
        var cloner = synthesizer.GetService(typeof(IVoiceCloner)) as IVoiceCloner;
        Assert.NotNull(cloner);
        var profile = await cloner.CreateVoiceAsync("reader", Recording(variant), cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal(PocketTtsSynthesizer.VoiceFamily, profile.Architecture);
        var frames = profile.Tensors[PocketTtsSynthesizer.VoiceFramesTensor];
        var expected = Floats(variant, "voice_frames");
        Assert.Equal([expected.Length / 1024, 1024], frames.Shape);
        double error = RelativeRms(frames.ToFloats(), expected);
        ParityReport.Write($"Pocket TTS voice cloning {variant} {(gpu ? "gpu" : "cpu")}: {frames.Shape[0]} voice frames, relative RMS {error:E2}");
        Assert.True(error < (gpu ? 2e-2 : 1e-3), $"voice frames relative RMS {error:E2}");
    }

    /// <summary>With the cloned voice (as a saved voice), the reference's noise and along its latents, every step agrees with the reference's.</summary>
    [Theory]
    [MemberData(nameof(VariantsOnDevices))]
    public async Task Teacher_forced_steps_with_a_cloned_voice_match_the_reference(string variant, bool gpu)
    {
        RequireFiles(variant);
        using var model = TtsModels.Load(TtsModels.Open(gpu), ModelOf(variant));
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var profile = await synthesizer.CreateVoiceAsync("reader", Recording(variant), cancellationToken: TestContext.Current.CancellationToken);
        var chunk = Info(variant).GetProperty("chunks")[0];
        var noise = Rows(Floats(variant, "c0_noise"), 32);
        var hidden = Rows(Floats(variant, "c0_hidden"), 1024);
        var eos = Floats(variant, "c0_eos");
        var latents = Rows(Floats(variant, "c0_latents"), 32);
        int step = 1;
        double hiddenError = 0;
        double latentError = 0;
        double eosError = 0;
        var generated = synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, SpeechVoice.FromProfile(profile), NoiseOf(noise), CancellationToken.None, latents,
            (h, e, latent) =>
            {
                if (step < hidden.Count)
                {
                    hiddenError = Math.Max(hiddenError, RelativeRms(h, hidden[step]));
                    eosError = Math.Max(eosError, Math.Abs(e - eos[step]));
                    if (step - 1 < latents.Count)
                    {
                        latentError = Math.Max(latentError, RelativeRms(latent, latents[step - 1]));
                    }
                }

                step++;
            }).ToList();
        ParityReport.Write($"Pocket TTS cloned voice {variant} {(gpu ? "gpu" : "cpu")}: teacher forced over {latents.Count} frames, hidden relative RMS {hiddenError:E2}, "
            + $"eos logit error {eosError:E2}, latent relative RMS {latentError:E2}");
        Assert.Equal(latents.Count, generated.Count);
        Assert.True(hiddenError < (gpu ? 2e-2 : 1e-3), $"hidden relative RMS {hiddenError:E2}");
        Assert.True(latentError < (gpu ? 2e-2 : 1e-3), $"latent relative RMS {latentError:E2}");
        Assert.True(eosError < (gpu ? 0.1 : 0.01), $"eos logit error {eosError:E2}");
    }

    /// <summary>
    /// With the recording as the request's voice and the reference's noise, free-running generation follows the reference's latents and ends within a few frames of it. f32
    /// rounding differences grow by about ten times every two or three frames along a free-running trajectory (teacher forced, each step agrees to 1e-6), so only the first
    /// frames are compared closely: in the measured run the first 10 latents agreed to 5e-5 (about 3e-3 around frame 20, O(1) from frame 31 on), and generation gave 83
    /// frames for the reference's 82.
    /// </summary>
    [Theory]
    [MemberData(nameof(Variants))]
    public void Free_running_generation_with_a_recording_follows_the_reference(string variant)
    {
        RequireFiles(variant);
        using var model = TtsModels.Load(TtsModels.Open(false), ModelOf(variant));
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var chunk = Info(variant).GetProperty("chunks")[0];
        var noise = Rows(Floats(variant, "c0_noise"), 32);
        var latents = Rows(Floats(variant, "c0_latents"), 32);
        int next = 0;
        var generated = synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, SpeechVoice.FromRecording(Recording(variant)), () => noise[Math.Min(next++, noise.Count - 1)],
            CancellationToken.None).ToList();
        const int close = 10;
        double error = RelativeRms(generated.Take(close).SelectMany(l => l).ToArray(), latents.Take(close).SelectMany(l => l).ToArray());
        ParityReport.Write($"Pocket TTS cloned voice {variant} cpu: free running {generated.Count} frames (reference {latents.Count}), first {close} latents relative RMS {error:E2}");
        Assert.True(error < 1e-3, $"latent relative RMS of the first {close} frames {error:E2}");
        Assert.InRange(generated.Count, latents.Count - 6, latents.Count + 6);
    }

    /// <summary>The model converted to a <c>.slm</c> package keeps the voice encoder: it clones the same voice frames.</summary>
    [Theory]
    [MemberData(nameof(Variants))]
    public async Task Package_round_trip_keeps_voice_cloning(string variant)
    {
        RequireFiles(variant);
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"pockettts-clone-{Guid.NewGuid():N}.slm");
        try
        {
            var token = TestContext.Current.CancellationToken;
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(ModelOf(variant), path, cancellationToken: token);
            using var original = TtsModels.Load(TtsModels.Open(false), ModelOf(variant));
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = (PocketTtsSynthesizer)TtsModels.Synthesizer(original);
            using var b = (PocketTtsSynthesizer)TtsModels.Synthesizer(packaged);
            Assert.True(b.CanClone);
            var recording = new AudioBuffer(Recording(variant).Samples[..(24000 * 3)], 24000);
            var expected = (await a.CreateVoiceAsync("reader", recording, cancellationToken: token)).Tensors[PocketTtsSynthesizer.VoiceFramesTensor].ToFloats();
            var actual = (await b.CreateVoiceAsync("reader", recording, cancellationToken: token)).Tensors[PocketTtsSynthesizer.VoiceFramesTensor].ToFloats();
            Assert.Equal(expected, actual);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// english_2026-01's config pads short inputs (<c>pad_with_spaces_for_short_inputs</c>, #1246): fewer than 5 words get 8 leading spaces, as the package's
    /// <c>prepare_text_prompt</c> with that config gives (outputs of pocket-tts 4.0.1).
    /// </summary>
    [Fact]
    public void Short_text_is_padded_as_the_variant_config_says()
    {
        TtsModels.Require(Path.Combine(TtsModels.PocketTtsCloning, "model.safetensors"));
        using var model = TtsModels.Load(TtsModels.Open(false), TtsModels.PocketTtsCloning);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var text = synthesizer.Text;
        Assert.Equal(("        Hello there.", 3), text.Prepare("hello there"));
        Assert.Equal(("        It's done.", 3), text.Prepare("it’s done,"));
        Assert.Equal(("        One two three four.", 3), text.Prepare("one two three four"));
        Assert.Equal(("One two three four five.", 1), text.Prepare("one two three four five"));
    }

    /// <summary>The per-variant settings of the package's configs override the language's (#1246); unknown variants fall back to the language prefix.</summary>
    [Theory]
    [InlineData("english", false, -4f, 2)]
    [InlineData("english_2026-10", false, -4f, 2)]
    [InlineData("english_2026-01", true, -4f, 2)]
    [InlineData("english_7m_refl_2026-10", false, -1f, 4)]
    [InlineData("english_2m_2026-10", false, -1f, 4)]
    [InlineData("german_24l", false, -4f, 14)]
    public void Variant_settings_override_the_language(string variant, bool padShort, float eosThreshold, int replacements)
    {
        var metadata = new Dictionary<string, object>(StringComparer.Ordinal);
        PocketTtsLanguages.AddTo(metadata, variant);
        Assert.Equal(padShort, metadata["pockettts.text.pad_short"]);
        Assert.Equal(eosThreshold, metadata["pockettts.eos_threshold"]);
        Assert.Equal(0.3f, metadata["pockettts.sampling.temperature"]);
        Assert.Equal(replacements, PocketTtsTextOptions.ParseReplacements((string)metadata["pockettts.text.replace"]).Count);
        Assert.Equal(variant, metadata["pockettts.language"]);
    }

    /// <summary>end_on_pause: the trailing quiet frames are cut, the last 20 ms fade out, 80 ms of zeros follow; a prompt shorter than one frame stays as it is.</summary>
    [Fact]
    public void End_on_pause_follows_the_reference()
    {
        const int rate = 24000;
        var samples = new float[rate];
        for (int i = 0; i < rate / 2; i++)
        {
            samples[i] = 0.5f * MathF.Sin(i * 0.05f);
        }

        // 1e-4 is 74 dB below the tone: trailing silence that is cut.
        for (int i = rate / 2; i < rate; i++)
        {
            samples[i] = 1e-4f;
        }

        var result = PocketTtsSynthesizer.EndOnPause(samples, rate);
        int end = rate / 2;
        Assert.Equal(end + 1920, result.Length);
        Assert.Equal(samples[end - 481], result[end - 481]);
        Assert.Equal(samples[end - 480], result[end - 480]);
        Assert.Equal(0f, result[end - 1]);
        Assert.Equal(samples[end - 240] * (1f - (240f / 479)), result[end - 240], 6);
        Assert.All(result[end..], v => Assert.Equal(0f, v));
        Assert.Equal([0.1f, 0.2f], PocketTtsSynthesizer.EndOnPause([0.1f, 0.2f], rate));
    }
}
