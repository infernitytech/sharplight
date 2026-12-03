using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Pocket TTS (kyutai/pocket-tts-without-voice-cloning, language english) against the pocket-tts package 4.0.1 (CPU, f32; <c>tools/make_pocket_tts_reference.py</c>): the chunks and
/// token ids, the flow language model's hidden states, end-of-speech logits and latents with the reference's noise (teacher forced and free running), and the Mimi decode.
/// </summary>
public class PocketTtsTests
{
    /// <summary>The reference cases: one chunk with the voice alba, and two chunks (a decimal number, a sentence sub-split at a comma) with the voice marius.</summary>
    public static TheoryData<string, bool> Cases => new() { { "alba", false }, { "alba", true }, { "marius-long", false }, { "marius-long", true } };

    private static string Reference(string @case, string name) => Path.Combine(TtsModels.PocketTtsReference, @case, name);

    private static float[] Floats(string @case, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Reference(@case, name + ".bin"))).ToArray();

    private static JsonElement Info(string @case) => JsonDocument.Parse(File.ReadAllText(Reference(@case, "info.json"))).RootElement;

    private static void RequireFiles(string @case = "alba")
        => TtsModels.Require(Path.Combine(TtsModels.PocketTts, "languages", "english", "model.safetensors"), Reference(@case, "info.json"));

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

    // The reference's noise, one row per flow language model call.
    private static Func<float[]> NoiseOf(List<float[]> rows)
    {
        int next = 0;
        return () => rows[next++];
    }

    [Theory]
    [InlineData("alba")]
    [InlineData("marius-long")]
    public void Chunks_and_tokens_match_the_reference(string @case)
    {
        RequireFiles(@case);
        using var model = TtsModels.Load(TtsModels.Open(false), TtsModels.PocketTts);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var info = Info(@case);
        var chunks = synthesizer.Text.Split(info.GetProperty("text").GetString()!, 50);
        var expected = info.GetProperty("chunks").EnumerateArray().ToList();
        Assert.Equal(expected.Count, chunks.Count);
        for (int c = 0; c < chunks.Count; c++)
        {
            var (prepared, _) = synthesizer.Text.Prepare(chunks[c]);
            Assert.Equal(expected[c].GetProperty("text").GetString(), prepared);
            Assert.Equal(expected[c].GetProperty("ids").EnumerateArray().Select(v => v.GetInt32()), synthesizer.Text.Encode(prepared));
        }

        Assert.Equal(27, synthesizer.Voices.Count);
        Assert.Equal("alba", synthesizer.DefaultVoice);

        // The release without voice cloning ships the Mimi encoder zeroed: the importer leaves it out, so the model cannot clone voices.
        Assert.Null(synthesizer.GetService(typeof(IVoiceCloner)));
    }

    [Fact]
    public void Text_preparation_follows_the_reference_rules()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(false), TtsModels.PocketTts);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var text = synthesizer.Text;
        Assert.Equal(("Hello there.", 3), text.Prepare("  hello there "));
        Assert.Equal(("Is it “yours”?", 3), text.Prepare("is it “yours”?"));
        Assert.Equal(("It's done.", 3), text.Prepare("it’s done,"));
        Assert.Equal(("One two three four five.", 1), text.Prepare("one two three four five"));
        var chunks = text.Split(string.Join(" ", Enumerable.Repeat("This is one sentence of a long text.", 12)), 50);
        Assert.True(chunks.Count > 1);
        Assert.All(chunks, c => Assert.True(text.Encode(c).Length <= 50, c));
    }

    /// <summary>With the reference's noise and along its latents, every step's hidden state, end-of-speech logit and latent agree with the reference's.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Teacher_forced_steps_match_the_reference(string @case, bool gpu)
    {
        RequireFiles(@case);
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.PocketTts);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var info = Info(@case);
        string voice = info.GetProperty("voice").GetString()!;
        int c = 0;
        foreach (var chunk in info.GetProperty("chunks").EnumerateArray())
        {
            var noise = Rows(Floats(@case, $"c{c}_noise"), 32);
            var hidden = Rows(Floats(@case, $"c{c}_hidden"), 1024);
            var eos = Floats(@case, $"c{c}_eos");
            var latents = Rows(Floats(@case, $"c{c}_latents"), 32);
            int step = 1;
            double hiddenError = 0;
            double latentError = 0;
            double eosError = 0;
            var generated = synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, voice, NoiseOf(noise), CancellationToken.None, latents, (h, e, latent) =>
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
            ParityReport.Write($"Pocket TTS {(gpu ? "gpu" : "cpu")} {@case} chunk {c}: teacher forced over {latents.Count} frames, hidden relative RMS {hiddenError:E2}, "
                + $"eos logit error {eosError:E2}, latent relative RMS {latentError:E2}");
            Assert.Equal(latents.Count, generated.Count);
            Assert.True(hiddenError < (gpu ? 2e-2 : 1e-3), $"hidden relative RMS {hiddenError:E2}");
            Assert.True(latentError < (gpu ? 2e-2 : 1e-3), $"latent relative RMS {latentError:E2}");
            Assert.True(eosError < (gpu ? 0.1 : 0.01), $"eos logit error {eosError:E2}");
            c++;
        }
    }

    /// <summary>With the reference's noise, free-running generation ends at the reference's frame and its latents stay close.</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Free_running_generation_with_the_reference_noise_matches(string @case, bool gpu)
    {
        RequireFiles(@case);
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.PocketTts);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var info = Info(@case);
        string voice = info.GetProperty("voice").GetString()!;
        int c = 0;
        foreach (var chunk in info.GetProperty("chunks").EnumerateArray())
        {
            var noise = Rows(Floats(@case, $"c{c}_noise"), 32);
            var latents = Rows(Floats(@case, $"c{c}_latents"), 32);
            var generated = synthesizer.GenerateLatents(chunk.GetProperty("text").GetString()!, voice, NoiseOf(noise), CancellationToken.None).ToList();
            double error = RelativeRms(generated.Take(latents.Count).SelectMany(l => l).ToArray(), latents.Take(generated.Count).SelectMany(l => l).ToArray());
            ParityReport.Write($"Pocket TTS {(gpu ? "gpu" : "cpu")} {@case} chunk {c}: free running {generated.Count} frames (reference {latents.Count}), latent relative RMS {error:E2}");
            Assert.Equal(latents.Count, generated.Count);
            Assert.True(error < (gpu ? 5e-2 : 1e-2), $"latent relative RMS {error:E2}");
            c++;
        }
    }

    /// <summary>The reference's latents decode to the package's audio (each chunk from a fresh decoder state, 5 ms fade-in).</summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public void Decoded_audio_matches_the_reference(string @case, bool gpu)
    {
        RequireFiles(@case);
        using var model = TtsModels.Load(TtsModels.Open(gpu), TtsModels.PocketTts);
        using var synthesizer = (PocketTtsSynthesizer)TtsModels.Synthesizer(model);
        var audio = new List<float>();
        for (int c = 0; c < Info(@case).GetProperty("chunks").GetArrayLength(); c++)
        {
            audio.AddRange(synthesizer.Decode(Rows(Floats(@case, $"c{c}_latents"), 32), TestContext.Current.CancellationToken).Samples.Span);
        }

        var reference = Floats(@case, "audio");
        Assert.Equal(reference.Length, audio.Count);
        double error = RelativeRms(audio.ToArray(), reference);
        ParityReport.Write($"Pocket TTS codec {(gpu ? "gpu" : "cpu")} {@case}: relative RMS {error:E2}");
        Assert.True(error < (gpu ? 1e-3 : 1e-4), $"relative RMS {error:E2}");
    }

    [Fact]
    public async Task Synthesizes_speech_and_streams_the_same_audio()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(false), TtsModels.PocketTts);
        using var synthesizer = TtsModels.Synthesizer(model);
        var options = new SpeechSynthesisOptions { Voice = "marius", Sampling = new SamplingOptions { Temperature = 0.3f, Seed = 7 } };
        var token = TestContext.Current.CancellationToken;
        var result = await synthesizer.SynthesizeAsync("Good morning. The weather is nice today, isn't it?", options, token);
        Assert.Equal(24000, result.Audio.SampleRate);
        Assert.InRange(result.Audio.Samples.Length, 24000, 24000 * 10);
        var streamed = new List<float>();
        await foreach (var buffer in synthesizer.SynthesizeStreamingAsync("Good morning. The weather is nice today, isn't it?", options, token))
        {
            streamed.AddRange(buffer.Samples.Span);
        }

        Assert.Equal(result.Audio.Samples.Length, streamed.Count);
        double error = RelativeRms(streamed.ToArray(), result.Audio.Samples.Span);
        Assert.True(error < 1e-4, $"streamed audio relative RMS {error:E2}");
    }

    /// <summary>The model converted to a <c>.slm</c> package and loaded again generates the same latents.</summary>
    [Fact]
    public void Package_round_trip_generates_the_same_latents()
    {
        RequireFiles();
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"pockettts-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(TtsModels.PocketTts, path, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(ModelKinds.SpeechSynthesis, ModelPackage.Inspect(path).Definition.Description.Kind);
            using var original = TtsModels.Load(TtsModels.Open(false), TtsModels.PocketTts);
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
