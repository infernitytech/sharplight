using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Package;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Kyutai TTS's real classifier-free guidance and audio-prefix voices (#1042) against the moshi package (<c>tools/make_moshi_tts_reference.py</c>, CPU, f32, cfg 2): the tiny
/// random model in kyutai/tts-0.75b-en-public's layout (<c>public</c>: no conditioners, 16 codebooks, a 5-entry text head; a 2.4 s recording as the audio prefix) and the
/// tiny tts-1.6b-en_fr layout without its distilled <c>cfg</c> condition (<c>nocfg</c>: a voice embedding cross-attended, real CFG with the conditions dropped in the null
/// branch). Teacher forced with the reference's sampled tokens: both branches' inputs, outputs and text logits, the guided depformer logits, the frames, the end step and
/// the transcript, and the kept audio.
/// </summary>
public class MoshiTtsGuidanceTests
{
    /// <summary>The cases: model folder and references.</summary>
    public static TheoryData<string> Cases => ["public", "nocfg"];

    private static (string Model, string Reference) Paths(string name)
        => name == "public" ? (TtsModels.TinyMoshiTtsPublic, TtsModels.TinyMoshiTtsPublicReference) : (TtsModels.TinyMoshiTtsNoCfg, TtsModels.TinyMoshiTtsNoCfgReference);

    private static JsonElement Meta(string reference) => JsonDocument.Parse(File.ReadAllText(Path.Combine(reference, "meta.json"))).RootElement;

    private static int[] Ints(string reference, string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(reference, name))).ToArray();

    private static float[] Floats(string reference, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(reference, name))).ToArray();

    private static (string Model, string Reference) Require(string name)
    {
        var (model, reference) = Paths(name);
        TtsModels.Require(Path.Combine(model, "config.json"), Path.Combine(reference, "lm_hidden_null.f32"));
        return (model, reference);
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

    private static string? VoiceFile(string model, JsonElement meta)
        => meta.GetProperty("multi_speaker").GetBoolean() ? Path.Combine(model, "voices", meta.GetProperty("voice").GetString()!) : null;

    [Theory]
    [MemberData(nameof(Cases))]
    public void Imports_with_real_guidance(string name)
    {
        var (model, reference) = Require(name);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu: false), model);
        using var synthesizer = Assert.IsType<MoshiSpeechSynthesizer>(TtsModels.Synthesizer(loaded));
        var meta = Meta(reference);
        Assert.True(synthesizer.RealGuidance);
        Assert.Empty(synthesizer.GuidanceScales);
        bool prefix = !meta.GetProperty("multi_speaker").GetBoolean();
        Assert.Equal(prefix, synthesizer.PrefixVoices);
        Assert.Equal(prefix, loaded.Description.TryGetComponent(MoshiAdapter.CodecEncoderRole, out _));
        Assert.Equal(prefix, synthesizer.GetService(typeof(IVoiceCloner)) is not null);
        if (prefix)
        {
            Assert.Empty(synthesizer.Voices);
            Assert.Null(synthesizer.DefaultVoice);
            Assert.Equal(2, synthesizer.Machine.SecondStreamAhead);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Conditions_and_prefix_match_the_reference(string name)
    {
        var (model, reference) = Require(name);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu: false), model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(loaded);
        var meta = Meta(reference);
        var entries = synthesizer.Entries(meta.GetProperty("text").GetString()!);
        Assert.Equal(meta.GetProperty("entries").EnumerateArray().Select(e => string.Join(',', e.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()))),
            entries.Select(e => string.Join(',', e.Tokens)));
        if (VoiceFile(model, meta) is { } file)
        {
            // The voice named by its file's path (#1042) gives the rows of the imported voice; the null branch's rows are the padding.
            var rows = synthesizer.VoiceRows(file);
            Assert.Equal(synthesizer.VoiceRows(meta.GetProperty("voice_name").GetString()!), rows);
            double cross = RelativeRms(rows, Floats(reference, "cross.f32"));
            var nullRows = synthesizer.NullVoiceRows(rows.Length / meta.GetProperty("dim").GetInt32() / MoshiSpeechSynthesizer.SpeakerSlots);
            double crossNull = RelativeRms(nullRows, Floats(reference, "cross_null.f32"));
            double sum = RelativeRms(synthesizer.ConditionSum(2f), Floats(reference, "condition_sum.f32"));
            double sumNull = RelativeRms(synthesizer.ConditionSum(null, dropped: true), Floats(reference, "condition_sum_null.f32"));
            ParityReport.Write($"Kyutai TTS {name} conditions: sum {sum:E2}, null sum {sumNull:E2}, voice rows {cross:E2}, null voice rows {crossNull:E2}");
            Assert.True(Math.Max(Math.Max(cross, crossNull), Math.Max(sum, sumNull)) < 1e-5);
        }
        else
        {
            // The audio prefix: Mimi codes of the recording, its last two frames dropped (get_prefix), against the package's text-zeroed prefix tokens.
            var expected = Ints(reference, "prefix.i32");
            int streams = meta.GetProperty("streams").GetInt32();
            int frames = meta.GetProperty("prefix_frames").GetInt32();
            var prefix = synthesizer.EncodePrefix(new AudioBuffer(Floats(reference, "prefix_audio.f32"), 24000), TestContext.Current.CancellationToken);
            Assert.Equal(frames, prefix.Count);
            int mismatches = 0;
            for (int f = 0; f < frames; f++)
            {
                Assert.Equal(-1, expected[f]);
                for (int q = 1; q < streams; q++)
                {
                    mismatches += prefix[f][q - 1] == expected[(q * frames) + f] ? 0 : 1;
                }
            }

            ParityReport.Write($"Kyutai TTS {name} prefix: {mismatches} of {frames * (streams - 1)} codes differ");
            Assert.Equal(0, mismatches);
        }
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Teacher_forced_generation_matches_the_reference(string name)
    {
        var (model, reference) = Require(name);
        using var loaded = TtsModels.Load(TtsModels.Open(gpu: false), model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(loaded);
        var meta = Meta(reference);
        int steps = meta.GetProperty("steps").GetInt32();
        int streams = meta.GetProperty("streams").GetInt32();
        int codebooks = streams - 1;
        int textOut = meta.GetProperty("text_card_out").GetInt32();
        int card = meta.GetProperty("card").GetInt32();
        int dim = meta.GetProperty("dim").GetInt32();
        var inputs = Ints(reference, "lm_inputs.i32");
        var nullInputs = Ints(reference, "lm_inputs_null.i32");
        var textTokens = Ints(reference, "lm_text_tokens.i32");
        var hidden = Floats(reference, "lm_hidden.f32");
        var nullHidden = Floats(reference, "lm_hidden_null.f32");
        var textLogits = Floats(reference, "lm_text_logits.f32");
        var nullTextLogits = Floats(reference, "lm_text_logits_null.f32");
        var depthSteps = Ints(reference, "depth_steps.i32");
        var depthTokens = Ints(reference, "depth_tokens.i32");
        var depthInputs = Ints(reference, "depth_inputs.i32");
        var depthLogits = Floats(reference, "depth_logits.f32");
        int depthLogitSteps = meta.GetProperty("depth_logit_steps").GetInt32();
        var frames = Ints(reference, "frames.i32");
        float scale = (float)meta.GetProperty("cfg").GetDouble();

        float[]? voice = VoiceFile(model, meta) is { } file ? synthesizer.VoiceRows(file) : null;
        IReadOnlyList<int[]>? prefix = null;
        if (meta.GetProperty("prefix_frames").GetInt32() > 0)
        {
            prefix = synthesizer.EncodePrefix(new AudioBuffer(Floats(reference, "prefix_audio.f32"), 24000), TestContext.Current.CancellationToken);
        }

        var generation = synthesizer.Start(synthesizer.Entries(meta.GetProperty("text").GetString()!), synthesizer.ConditionSum(scale), voice,
            guidance: synthesizer.Guide(scale, voice), prefix: prefix);
        int inputMismatches = 0;
        int nullInputMismatches = 0;
        int depthInputMismatches = 0;
        double worstText = 0;
        double worstHidden = 0;
        double worstNullText = 0;
        double worstNullHidden = 0;
        double worstDepth = 0;
        generation.Observe = (t, input, h, logits) =>
        {
            inputMismatches += input.AsSpan().SequenceEqual(inputs.AsSpan(t * streams, streams)) ? 0 : 1;
            worstText = Math.Max(worstText, RelativeRms(logits, textLogits.AsSpan(t * textOut, textOut)));
            worstHidden = Math.Max(worstHidden, RelativeRms(h, hidden.AsSpan(t * dim, dim)));
        };
        generation.ObserveNull = (t, input, h, logits) =>
        {
            nullInputMismatches += input.AsSpan().SequenceEqual(nullInputs.AsSpan(t * streams, streams)) ? 0 : 1;
            worstNullText = Math.Max(worstNullText, RelativeRms(logits, nullTextLogits.AsSpan(t * textOut, textOut)));
            worstNullHidden = Math.Max(worstNullHidden, RelativeRms(h, nullHidden.AsSpan(t * dim, dim)));
        };
        generation.ObserveDepth = (t, k, input, logits) =>
        {
            int run = Array.IndexOf(depthSteps, t);
            Assert.True(run >= 0, $"the depformer ran at step {t}, the reference's did not");
            depthInputMismatches += depthInputs[(run * codebooks) + k] == input ? 0 : 1;
            if (run < depthLogitSteps)
            {
                worstDepth = Math.Max(worstDepth, RelativeRms(logits, depthLogits.AsSpan(((run * codebooks) + k) * card, card)));
            }
        };
        generation.Choose = (t, stream, _) => stream == 0 ? textTokens[2 * t] : depthTokens[(Array.IndexOf(depthSteps, t) * codebooks) + stream - 1];
        while (generation.Step(TestContext.Current.CancellationToken))
        {
        }

        int frameMismatches = Enumerable.Range(0, generation.Frames.Count).Count(j => !generation.Frames[j].AsSpan().SequenceEqual(frames.AsSpan(j * streams, streams)));
        ParityReport.Write($"Kyutai TTS {name} teacher-forced cpu: {generation.Steps} steps, {inputMismatches} / {nullInputMismatches} input mismatches, text logits "
            + $"{worstText:E2} / null {worstNullText:E2}, output {worstHidden:E2} / null {worstNullHidden:E2}, guided depformer logits {worstDepth:E2}, {frameMismatches} frame mismatches");
        Assert.Equal(steps, generation.Steps);
        Assert.Equal(0, inputMismatches);
        Assert.Equal(0, nullInputMismatches);
        Assert.Equal(0, depthInputMismatches);
        Assert.Equal(frames.Length / streams, generation.Frames.Count);
        Assert.Equal(0, frameMismatches);
        Assert.Equal(meta.GetProperty("end_step").GetInt32(), generation.State.EndStep);
        Assert.Equal(meta.GetProperty("transcript").EnumerateArray().Select(w => (w[0].GetString()!, w[1].GetInt32())), generation.State.Transcript);
        // The public layout's text head has 5 entries: their relative RMS moves more than the 8000-entry head's (1.1-1.4e-3 at outputs of 5e-4).
        Assert.True(Math.Max(worstText, worstNullText) < (textOut < 100 ? 3e-3 : 1e-3), $"text logits relative RMS {worstText:E2} / {worstNullText:E2}");
        Assert.True(Math.Max(worstHidden, worstNullHidden) < 1e-3, $"output relative RMS {worstHidden:E2} / {worstNullHidden:E2}");
        Assert.True(worstDepth < 1e-3, $"guided depformer logits relative RMS {worstDepth:E2}");

        var expected = Floats(reference, "audio.f32");
        Assert.Equal(meta.GetProperty("samples").GetInt32(), generation.AudioFrames * synthesizer.FrameSamples);
        var audio = generation.Decode(0, generation.AudioFrames);
        double rms = RelativeRms(audio, expected);
        ParityReport.Write($"Kyutai TTS {name} Mimi decode cpu: relative RMS {rms:E2} over {audio.Length} samples");
        // Audio that starts past the decode context (a long prefix: the real model with jfk.wav) differs from the package's streaming decode by the history beyond it.
        bool deep = generation.FirstAudioFrame - synthesizer.DelaySteps > MoshiSpeechSynthesizer.DecodeContextFrames;
        Assert.True(rms < (deep ? 5e-2 : 1e-2), $"audio relative RMS {rms:E2}");
    }

    /// <summary>
    /// The voice of a request: by file path (a WAV for prefix models, a kyutai/tts-voices file otherwise) equals the reference recording / imported voice; a saved voice
    /// (<see cref="IVoiceCloner"/>) speaks exactly like its recording; the model survives a <c>.slm</c> round trip.
    /// </summary>
    [Theory]
    [MemberData(nameof(Cases))]
    public async Task Voices_by_path_and_saved_voices(string name)
    {
        var (model, reference) = Require(name);
        var meta = Meta(reference);
        var ct = TestContext.Current.CancellationToken;
        string text = "Hello there. How are you?";
        var seeded = new SpeechSynthesisOptions { Sampling = new SamplingOptions { Seed = 7 } };
        string folder = Path.Combine(Environment.GetEnvironmentVariable("SHARPLIGHT_WORK") ?? Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string package = Path.Combine(folder, $"moshi-tts-{name}-{Guid.NewGuid():N}.slm");
        try
        {
            using var loaded = TtsModels.Load(TtsModels.Open(false), model);
            using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(loaded);
            SpeechSynthesisResult byPath;
            if (VoiceFile(model, meta) is { } file)
            {
                byPath = await synthesizer.SynthesizeAsync(text, seeded with { Voice = file }, ct);
                var byName = await synthesizer.SynthesizeAsync(text, seeded with { Voice = meta.GetProperty("voice_name").GetString() }, ct);
                Assert.Equal(byName.Audio.Samples.ToArray(), byPath.Audio.Samples.ToArray());
                await Assert.ThrowsAsync<NotSupportedException>(() => synthesizer.SynthesizeAsync(text, seeded with { Voice = SpeechVoice.FromRecording(byName.Audio) }, ct));
            }
            else
            {
                string wav = Path.Combine(model, "voice.wav");
                TtsModels.Require(wav);
                byPath = await synthesizer.SynthesizeAsync(text, seeded with { Voice = wav }, ct);
                var byRecording = await synthesizer.SynthesizeAsync(text, seeded with { Voice = SpeechVoice.FromRecording(WavFile.Read(wav)) }, ct);
                Assert.Equal(byRecording.Audio.Samples.ToArray(), byPath.Audio.Samples.ToArray());
                var cloner = (IVoiceCloner)synthesizer.GetService(typeof(IVoiceCloner))!;
                var profile = await cloner.CreateVoiceAsync("tiny", WavFile.Read(wav), cancellationToken: ct);
                Assert.Equal([meta.GetProperty("prefix_frames").GetInt32(), meta.GetProperty("dep_q").GetInt32()], profile.Tensor("codes").Shape);
                var bySaved = await synthesizer.SynthesizeAsync(text, seeded with { Voice = profile }, ct);
                Assert.Equal(byRecording.Audio.Samples.ToArray(), bySaved.Audio.Samples.ToArray());
                var unprompted = await synthesizer.SynthesizeAsync(text, seeded, ct);
                Assert.True(unprompted.Audio.Samples.Length > 0);
            }

            Assert.True(byPath.Audio.Samples.Length > 0 && byPath.Audio.Samples.Length % 1920 == 0);
            Assert.All(byPath.Audio.Samples.ToArray(), s => Assert.True(float.IsFinite(s) && Math.Abs(s) <= 1f));
            var unguided = await synthesizer.SynthesizeAsync(text, seeded with { Voice = byPath.Voice == "reference" ? null : byPath.Voice, GuidanceScale = 1f }, ct);
            Assert.True(unguided.Audio.Samples.Length > 0);

            TtsModels.Services.GetRequiredService<PackageTools>().Convert(model, package, cancellationToken: TestContext.Current.CancellationToken);
            using var packaged = TtsModels.Load(TtsModels.Open(false), package);
            using var fromPackage = TtsModels.Synthesizer(packaged);
            var again = await fromPackage.SynthesizeAsync(text, seeded with { Voice = byPath.Voice == "reference" ? Path.Combine(model, "voice.wav") : byPath.Voice }, ct);
            Assert.Equal(byPath.Audio.Samples.ToArray(), again.Audio.Samples.ToArray());
        }
        finally
        {
            File.Delete(package);
        }
    }
}
