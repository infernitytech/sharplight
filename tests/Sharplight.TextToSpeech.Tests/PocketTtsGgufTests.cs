using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// llama.cpp's GGUF pair of Pocket TTS (HEAD bf062c6's <c>convert_hf_to_gguf.py</c> on the english language folder, <c>--outtype f32</c>: the <c>pockettts</c> text model and
/// the <c>pockettts_gen</c> mmproj, in <c>~/models/tts/pocket-tts-gguf</c>) against the safetensors import (the same canonical weights; the codec's convolutions are f16 in the
/// GGUF), the pocket-tts package's references (the GGUF voices are frames the converter fits to the shipped caches, so they are close, not equal) and llama.cpp's
/// <c>llama-tts</c> at temperature 0 (no flow noise in either engine; <c>llamacpp-ref/README.md</c>).
/// </summary>
public class PocketTtsGgufTests
{
    private static string Folder => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "tts", "pocket-tts-gguf");

    private static string Text => Path.Combine(Folder, "pocket-tts-english-f32.gguf");

    private static string Projector => Path.Combine(Folder, "mmproj-pocket-tts-english-f32.gguf");

    private static string Safetensors => Path.Combine(TtsModels.PocketTts, "languages", "english");

    private static void RequireFiles() => TtsModels.Require(Text, Projector, Path.Combine(Safetensors, "model.safetensors"));

    private static string Reference(string @case, string name) => Path.Combine(TtsModels.PocketTtsReference, @case, name);

    private static float[] Floats(string @case, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Reference(@case, name + ".bin"))).ToArray();

    private static List<float[]> Rows(float[] values, int width) => [.. Enumerable.Range(0, values.Length / width).Select(r => values.AsSpan(r * width, width).ToArray())];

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

    private static ModelImporterCatalog Importers => TtsModels.Services.GetRequiredService<ModelImporterCatalog>();

    /// <summary>The text GGUF alone loads with its projector, found beside it.</summary>
    private static TaskModel LoadGguf(bool gpu) => TtsModels.Load(TtsModels.Open(gpu), Text);

    [Fact]
    public void The_text_model_finds_its_gen_projector_beside_it()
    {
        RequireFiles();
        Assert.Equal(Projector, Importers.FindCompanions(Text)[AuxiliaryRoles.Mmproj]);
        Assert.Empty(Importers.FindCompanions(Projector));
    }

    /// <summary>Every canonical weight of the safetensors import has its GGUF counterpart with the same values (the codec's f16 convolutions rounded alike), and the hyper-parameters agree.</summary>
    [Fact]
    public void The_gguf_pair_maps_onto_the_safetensors_weights()
    {
        RequireFiles();
        var set = Importers.OpenSet(Text);
        var gguf = PocketTtsAdapter.Combine(set);
        var hf = Importers.Open(Safetensors);
        try
        {
            Assert.Equal(PocketTtsAdapter.Architecture, gguf.Architecture);
            int compared = 0;
            foreach (var (name, weight) in hf.Weights)
            {
                var expected = WeightConversions.ReadFloats(weight);
                float[] actual;
                if (name.EndsWith(".self_attn.in_proj.weight", StringComparison.Ordinal) && name.StartsWith("flow_lm.", StringComparison.Ordinal))
                {
                    string stem = name[..^"in_proj.weight".Length];
                    actual = [.. new[] { "q", "k", "v" }.SelectMany(p => WeightConversions.ReadFloats(gguf.Weights[$"{stem}{p}_proj.weight"]))];
                }
                else if (name == "flow_lm.bos_emb")
                {
                    // Stored only through input_linear: compare the projected row.
                    var inputLinear = WeightConversions.ReadFloats(hf.Weights["flow_lm.input_linear.weight"]);
                    int latent = expected.Length;
                    expected = [.. Enumerable.Range(0, inputLinear.Length / latent).Select(o => (float)Enumerable.Range(0, latent).Sum(i => (double)inputLinear[(o * latent) + i] * expected[i]))];
                    actual = WeightConversions.ReadFloats(gguf.Weights["flow_lm.bos_row"]);
                    Assert.True(RelativeRms(actual, expected) < 1e-6, name);
                    compared++;
                    continue;
                }
                else
                {
                    Assert.True(gguf.Weights.ContainsKey(name), $"the GGUF pair lacks {name}");
                    Assert.Equal(weight.Shape.Elements(), gguf.Weights[name].Shape.Elements());
                    actual = WeightConversions.ReadFloats(gguf.Weights[name]);
                    if (gguf.Weights[name].Shape.Rank == 3 && name.StartsWith("codec.", StringComparison.Ordinal) && name != "codec.quantizer.output_proj.weight")
                    {
                        expected = [.. expected.Select(v => (float)(Half)v)];
                    }
                }

                Assert.Equal(expected.Length, actual.Length);
                Assert.True(expected.AsSpan().SequenceEqual(actual), $"{name} differs");
                compared++;
            }

            Assert.Equal(hf.Weights.Count, compared);
            foreach (var (key, value) in hf.Metadata.Where(kv => kv.Key.StartsWith(PocketTtsAdapter.Architecture + ".", StringComparison.Ordinal)))
            {
                Assert.True(gguf.Metadata.TryGetValue(key, out var other), $"the GGUF pair lacks {key}");
                Assert.Equal(Format(value), Format(other));
            }

            var voices = gguf.Attachments.Keys.Where(k => k.StartsWith(PocketTtsAdapter.VoiceFramesPrefix, StringComparison.Ordinal)).Count();
            Assert.Equal(27, voices);
        }
        finally
        {
            gguf.DisposeResources();
            hf.DisposeResources();
        }
    }

    private static string Format(object value) => value is Array array
        ? string.Join(",", array.Cast<object>().Select(v => Convert.ToString(v, CultureInfo.InvariantCulture)))
        : Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";

    [Fact]
    public void The_text_model_alone_names_the_missing_projector()
    {
        RequireFiles();
        string folder = Path.Combine(Environment.GetEnvironmentVariable("SHARPLIGHT_WORK") ?? Path.GetTempPath(), $"pockettts-gguf-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string alone = Path.Combine(folder, Path.GetFileName(Text));
            File.CreateSymbolicLink(alone, Text);
            var error = Assert.ThrowsAny<NotSupportedException>(() => TtsModels.Load(TtsModels.Open(false), alone).Dispose());
            Assert.Contains("pockettts_gen", error.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>The GGUF's tokenizer (SentencePiece unigram) gives the reference's ids for its chunks; the voices are the release's.</summary>
    [Theory]
    [InlineData("alba")]
    [InlineData("marius-long")]
    public void Tokens_match_the_reference(string @case)
    {
        RequireFiles();
        TtsModels.Require(Reference(@case, "info.json"));
        using var model = LoadGguf(false);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var info = JsonDocument.Parse(File.ReadAllText(Reference(@case, "info.json"))).RootElement;
        foreach (var chunk in info.GetProperty("chunks").EnumerateArray())
        {
            Assert.Equal(chunk.GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()), synthesizer.Text.Encode(chunk.GetProperty("text").GetString()!));
        }

        Assert.Equal(27, synthesizer.Voices.Count);
        Assert.Equal("alba", synthesizer.DefaultVoice);
    }

    /// <summary>
    /// With the reference's noise, the GGUF model (its voice prompted from the converter's frames) follows the reference's latents: the frames' caches are close to the
    /// shipped ones, so the latents differ a little; the frame count is the reference's.
    /// </summary>
    [Theory]
    [InlineData("alba")]
    [InlineData("marius-long")]
    public void Latents_with_the_reference_noise_stay_close(string @case)
    {
        RequireFiles();
        TtsModels.Require(Reference(@case, "info.json"));
        using var model = LoadGguf(false);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var info = JsonDocument.Parse(File.ReadAllText(Reference(@case, "info.json"))).RootElement;
        string voice = info.GetProperty("voice").GetString()!;
        int c = 0;
        foreach (var chunk in info.GetProperty("chunks").EnumerateArray())
        {
            var noise = Rows(Floats(@case, $"c{c}_noise"), 32);
            var latents = Rows(Floats(@case, $"c{c}_latents"), 32);
            int next = 0;
            var teacherForced = new List<double>();
            synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, voice, () => noise[next++], CancellationToken.None, latents, (_, _, latent) =>
            {
                if (teacherForced.Count < latents.Count)
                {
                    teacherForced.Add(RelativeRms(latent, latents[teacherForced.Count]));
                }
            }).ToList();
            double forced = Math.Sqrt(teacherForced.Average(e => e * e));
            next = 0;
            var generated = synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, voice, () => noise[next++], CancellationToken.None).ToList();
            ParityReport.Write($"Pocket TTS GGUF {@case} chunk {c}: teacher forced latent relative RMS {forced:E2} (worst frame {teacherForced.Max():E2}); "
                + $"free running {generated.Count} frames (reference {latents.Count})");
            Assert.True(forced < 0.1, $"teacher forced latent relative RMS {forced:E2}");
            Assert.InRange(generated.Count, latents.Count - 3, latents.Count + 3);
            c++;
        }
    }

    /// <summary>The GGUF codec (f16 convolutions) decodes the reference's latents to the package's audio.</summary>
    [Fact]
    public void Decoded_audio_of_the_reference_latents_matches()
    {
        RequireFiles();
        TtsModels.Require(Reference("alba", "info.json"));
        using var model = LoadGguf(false);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var audio = synthesizer.Decode(Rows(Floats("alba", "c0_latents"), 32), TestContext.Current.CancellationToken).Samples.ToArray();
        var reference = Floats("alba", "audio");
        Assert.Equal(reference.Length, audio.Length);
        double error = RelativeRms(audio, reference);
        ParityReport.Write($"Pocket TTS GGUF codec alba: relative RMS {error:E2}");
        Assert.True(error < 1e-2, $"relative RMS {error:E2}");
    }

    /// <summary>
    /// At temperature 0 (no flow noise) the GGUF pair speaks llama.cpp's <c>llama-tts</c> audio (f32 KV cache, 16-bit WAV): the same length, the first frames equal to the
    /// WAV's rounding (after the reference's 5 ms fade-in, which llama.cpp leaves out) and the same loudness envelope. Sample by sample the two engines drift apart later,
    /// as autoregressive decoding at temperature 0 amplifies rounding: llama.cpp's own f16 and f32 KV caches give waveforms 0.5 relative RMS apart.
    /// </summary>
    [Theory]
    [InlineData("alba", "Hello there, this is a test of the speech model.")]
    [InlineData("marius", "Good morning. The weather is nice today, isn't it?")]
    public async Task Speech_at_temperature_zero_matches_llama_tts(string voice, string text)
    {
        RequireFiles();
        string wav = Path.Combine(Folder, "llamacpp-ref", $"{voice}-temp0.wav");
        TtsModels.Require(wav);
        using var model = LoadGguf(false);
        using var synthesizer = TtsModels.Synthesizer(model);
        var options = new SpeechSynthesisOptions { Voice = voice, Sampling = new SamplingOptions { Temperature = 0f, Seed = 1 } };
        var result = await synthesizer.SynthesizeAsync(text, options, TestContext.Current.CancellationToken);
        var audio = result.Audio.Samples.ToArray();
        var reference = WavFile.Read(wav).Samples.ToArray();
        Assert.Equal(reference.Length, audio.Length);
        const int Frame = 1920;
        int fade = synthesizer.SampleRate / 200;
        double start = RelativeRms(audio.AsSpan(fade, (4 * Frame) - fade), reference.AsSpan(fade, (4 * Frame) - fade));
        double[] Envelope(float[] x) => [.. Enumerable.Range(0, x.Length / Frame).Select(f => 20 * Math.Log10(Math.Sqrt(x.AsSpan(f * Frame, Frame).ToArray().Average(v => (double)v * v)) + 1e-5))];
        var expected = Envelope(reference);
        var actual = Envelope(audio);
        var loud = Enumerable.Range(0, expected.Length).Where(f => expected[f] > -40).ToList();
        double meanDb = loud.Average(f => Math.Abs(expected[f] - actual[f]));
        double worstDb = loud.Max(f => Math.Abs(expected[f] - actual[f]));
        double error = RelativeRms(audio, reference);
        ParityReport.Write($"Pocket TTS GGUF cpu vs llama-tts, {voice} at temperature 0: {audio.Length / Frame} frames as llama.cpp, first 4 frames relative RMS {start:E2}, "
            + $"loudness per frame within {meanDb:F2} dB (worst {worstDb:F2} dB), whole waveform relative RMS {error:E2}");
        Assert.True(start < 0.1, $"first frames relative RMS {start:E2}");
        Assert.True(meanDb < 1 && worstDb < 3, $"loudness per frame {meanDb:F2} dB (worst {worstDb:F2} dB)");
    }

    /// <summary>The pair converted to one <c>.slm</c> package (the projector as auxiliary) generates the same latents as the GGUF files.</summary>
    [Fact]
    public void Package_of_the_pair_generates_the_same_latents()
    {
        RequireFiles();
        string folder = Path.Combine(Environment.GetEnvironmentVariable("SHARPLIGHT_WORK") ?? Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"pockettts-gguf-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<ModelConverter>().Convert(Text, path, null, [new(AuxiliaryRoles.Mmproj, Projector)]);
            using var original = LoadGguf(false);
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = (PocketTtsSynthesizer)TtsModels.Synthesizer(original);
            using var b = (PocketTtsSynthesizer)TtsModels.Synthesizer(packaged);
            Assert.Equal(a.Voices, b.Voices);
            var options = new SpeechSynthesisOptions { Sampling = new SamplingOptions { Temperature = 0.3f, Seed = 3 } };
            var expected = a.GenerateLatents("Hello there.", "jean", a.NoiseFor(options), CancellationToken.None).Take(8).ToList();
            var actual = b.GenerateLatents("Hello there.", "jean", b.NoiseFor(options), CancellationToken.None).Take(8).ToList();
            Assert.Equal(8, actual.Count);
            for (int i = 0; i < 8; i++)
            {
                Assert.Equal(expected[i], actual[i]);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
