using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Speech;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Kyutai's delayed-streams TTS (<c>tools/make-tiny-moshi-tts.py</c>'s tiny random model in kyutai/tts-1.6b-en_fr's layout; <c>SHARPLIGHT_MOSHI_TTS</c> / <c>_REF</c> for
/// another) against the moshi package (CPU, f32; <c>tools/make_moshi_tts_reference.py</c>: <c>TTSModel.generate</c> as <c>simple_generate</c> runs it, sampling with a seed):
/// the script's entries, the summed conditions and the voice's cross-attention rows, then a generation teacher-forced with the reference's sampled tokens — every step's 33
/// input tokens (the state machine's text stream with the second stream muxed in, the delayed codebooks), the text logits, the temporal transformer's output, the depformer's
/// logits and the re-aligned frames — and the Mimi decode of those frames against the package's audio.
/// </summary>
public class MoshiTtsTests
{
    private static string Model => TtsModels.TinyMoshiTts;

    private static string Reference => TtsModels.TinyMoshiTtsReference;

    private static JsonElement Meta() => JsonDocument.Parse(File.ReadAllText(Path.Combine(Reference, "meta.json"))).RootElement;

    private static int[] Ints(string name) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(Reference, name))).ToArray();

    private static float[] Floats(string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(Reference, name))).ToArray();

    private static void RequireFiles() => TtsModels.Require(Path.Combine(Model, "config.json"), Path.Combine(Reference, "frames.i32"));

    private static string Voice => Meta().GetProperty("voice_name").GetString()!;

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

    [Fact]
    public void Imports_as_a_speech_synthesis_model()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: false), Model);
        Assert.Equal(ModelKinds.SpeechSynthesis, model.Description.Kind);
        using var synthesizer = Assert.IsType<MoshiSpeechSynthesizer>(TtsModels.Synthesizer(model));
        Assert.Equal(24000, synthesizer.SampleRate);
        Assert.Equal(Meta().GetProperty("delay_steps").GetInt32(), synthesizer.DelaySteps);
        Assert.Contains(Voice, synthesizer.Voices);
        Assert.Equal([1f, 1.5f, 2f, 2.5f, 3f, 3.5f, 4f], synthesizer.GuidanceScales);
        Assert.Equal(2, synthesizer.Machine.SecondStreamAhead);
    }

    [Fact]
    public void Script_entries_match_the_reference()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: false), Model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(model);
        var meta = Meta();
        var entries = synthesizer.Entries(meta.GetProperty("text").GetString()!);
        var expected = meta.GetProperty("entries").EnumerateArray().ToList();
        Assert.Equal(expected.Count, entries.Count);
        for (int i = 0; i < entries.Count; i++)
        {
            Assert.Equal(expected[i].GetProperty("text").GetString(), entries[i].Text);
            Assert.Equal(expected[i].GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32()), entries[i].Tokens);
            Assert.Equal(expected[i].GetProperty("padding").GetInt32(), entries[i].Padding);
        }

        // Pauses and the package's character replacements.
        var pause = synthesizer.Entries("""Wait: <break time="0.5s"/> (now)""");
        Assert.Equal(["Wait", "", "now"], pause.Select(e => e.Text));
        Assert.Equal(6, pause[1].Padding);
        Assert.Empty(pause[1].Tokens);
    }

    [Fact]
    public void Conditions_match_the_reference()
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu: false), Model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(model);
        var sum = synthesizer.ConditionSum((float)Meta().GetProperty("cfg").GetDouble());
        var cross = synthesizer.VoiceRows(Voice);
        double sumRms = RelativeRms(sum, Floats("condition_sum.f32"));
        double crossRms = RelativeRms(cross, Floats("cross.f32"));
        ParityReport.Write($"Kyutai TTS conditions: summed relative RMS {sumRms:E2}, voice rows {crossRms:E2}");
        Assert.Equal(Floats("cross.f32").Length, cross.Length);
        Assert.True(sumRms < 1e-5, $"summed conditions relative RMS {sumRms:E2}");
        Assert.True(crossRms < 1e-5, $"voice rows relative RMS {crossRms:E2}");
        Assert.Throws<ArgumentException>(() => synthesizer.ConditionSum(1.7f));
    }

    /// <summary>
    /// The reference's generation, its sampled tokens forced: the inputs follow from the state machine and the delays exactly, the logits and outputs from the graphs, and the
    /// frames and the end step equal the package's.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Teacher_forced_generation_matches_the_reference(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(model);
        var meta = Meta();
        int steps = meta.GetProperty("steps").GetInt32();
        int streams = 33;
        int textCard = meta.GetProperty("text_card").GetInt32();
        int card = meta.GetProperty("card").GetInt32();
        int dim = meta.GetProperty("dim").GetInt32();
        var inputs = Ints("lm_inputs.i32");
        var textTokens = Ints("lm_text_tokens.i32");
        var hidden = Floats("lm_hidden.f32");
        var textLogits = Floats("lm_text_logits.f32");
        var depthSteps = Ints("depth_steps.i32");
        var depthTokens = Ints("depth_tokens.i32");
        var depthInputs = Ints("depth_inputs.i32");
        var depthLogits = Floats("depth_logits.f32");
        int depthLogitSteps = meta.GetProperty("depth_logit_steps").GetInt32();
        var frames = Ints("frames.i32");

        var generation = synthesizer.Start(synthesizer.Entries(meta.GetProperty("text").GetString()!),
            synthesizer.ConditionSum((float)meta.GetProperty("cfg").GetDouble()), synthesizer.VoiceRows(Voice));
        int inputMismatches = 0;
        double worstText = 0;
        double worstHidden = 0;
        double worstDepth = 0;
        int depthInputMismatches = 0;
        generation.Observe = (t, input, h, logits) =>
        {
            if (!input.AsSpan().SequenceEqual(inputs.AsSpan(t * streams, streams)))
            {
                inputMismatches++;
            }

            worstText = Math.Max(worstText, RelativeRms(logits, textLogits.AsSpan(t * textCard, textCard)));
            worstHidden = Math.Max(worstHidden, RelativeRms(h, hidden.AsSpan(t * dim, dim)));
        };
        generation.ObserveDepth = (t, k, input, logits) =>
        {
            int run = Array.IndexOf(depthSteps, t);
            Assert.True(run >= 0, $"the depformer ran at step {t}, the reference's did not");
            if (depthInputs[(run * 32) + k] != input)
            {
                depthInputMismatches++;
            }

            if (run < depthLogitSteps)
            {
                worstDepth = Math.Max(worstDepth, RelativeRms(logits, depthLogits.AsSpan(((run * 32) + k) * card, card)));
            }
        };
        generation.Choose = (t, stream, _) => stream == 0 ? textTokens[2 * t] : depthTokens[(Array.IndexOf(depthSteps, t) * 32) + stream - 1];
        while (generation.Step(TestContext.Current.CancellationToken))
        {
        }

        int frameMismatches = Enumerable.Range(0, generation.Frames.Count).Count(j => !generation.Frames[j].AsSpan().SequenceEqual(frames.AsSpan(j * streams, streams)));
        ParityReport.Write($"Kyutai TTS teacher-forced {(gpu ? "gpu" : "cpu")}: {generation.Steps} steps, {inputMismatches} input mismatches, text logits worst relative RMS "
            + $"{worstText:E2}, output {worstHidden:E2}, depformer logits {worstDepth:E2}, {frameMismatches} frame mismatches");
        Assert.Equal(steps, generation.Steps);
        Assert.Equal(0, inputMismatches);
        Assert.Equal(0, depthInputMismatches);
        Assert.Equal(frames.Length / streams, generation.Frames.Count);
        Assert.Equal(0, frameMismatches);
        Assert.Equal(meta.GetProperty("end_step").GetInt32(), generation.State.EndStep);
        Assert.Equal(meta.GetProperty("transcript").EnumerateArray().Select(w => (w[0].GetString()!, w[1].GetInt32())), generation.State.Transcript);
        double tolerance = gpu ? 2e-2 : 1e-3;
        Assert.True(worstText < tolerance, $"text logits relative RMS {worstText:E2}");
        Assert.True(worstHidden < tolerance, $"output relative RMS {worstHidden:E2}");
        Assert.True(worstDepth < tolerance, $"depformer logits relative RMS {worstDepth:E2}");

        // The kept audio: frames from the audio delay on, two dropped, cut at the end step, decoded by Mimi.
        var expected = Floats("audio.f32");
        Assert.Equal(meta.GetProperty("samples").GetInt32(), generation.AudioFrames * synthesizer.FrameSamples);
        var audio = generation.Decode(0, generation.AudioFrames);
        double rms = RelativeRms(audio, expected);
        ParityReport.Write($"Kyutai TTS Mimi decode {(gpu ? "gpu" : "cpu")}: relative RMS {rms:E2} over {audio.Length} samples");
        Assert.Equal(expected.Length, audio.Length);
        Assert.True(rms < (gpu ? 5e-2 : 1e-2), $"audio relative RMS {rms:E2}");
    }

    /// <summary>
    /// Voices in a <c>tts-voices</c> folder beside the release (kyutai/tts-voices downloaded next to it, as the catalog's companion installs it) import like those in
    /// the release's own <c>voices/</c>, under the same names.
    /// </summary>
    [Fact]
    public void Voices_beside_the_release_folder_import()
    {
        RequireFiles();
        var root = Directory.CreateTempSubdirectory("moshi-tts-voices-");
        try
        {
            string release = Path.Combine(root.FullName, "release");
            Directory.CreateDirectory(release);
            foreach (string file in Directory.EnumerateFiles(Model))
            {
                File.CreateSymbolicLink(Path.Combine(release, Path.GetFileName(file)), file);
            }

            string voices = Path.Combine(Model, "voices");
            foreach (string file in Directory.EnumerateFiles(voices, "*.safetensors", SearchOption.AllDirectories))
            {
                string target = Path.Combine(root.FullName, "tts-voices", Path.GetRelativePath(voices, file));
                Directory.CreateDirectory(Path.GetDirectoryName(target)!);
                File.CreateSymbolicLink(target, file);
            }

            using var original = TtsModels.Load(TtsModels.Open(gpu: false), Model);
            using var beside = TtsModels.Load(TtsModels.Open(gpu: false), release);
            using var a = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(original);
            using var b = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(beside);
            Assert.Equal(a.Voices, b.Voices);
            Assert.Equal(a.VoiceRows(Voice), b.VoiceRows(Voice));
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    /// <summary>Synthesis with a seed is repeatable, streams the same audio as the whole call, and survives a <c>.slm</c> round trip.</summary>
    [Fact]
    public async Task Synthesis_streams_and_survives_a_package_round_trip()
    {
        RequireFiles();
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"moshi-tts-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(Model, path, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(ModelKinds.SpeechSynthesis, ModelPackage.Inspect(path).Definition.Description.Kind);
            var options = new SpeechSynthesisOptions { Voice = Voice, Sampling = new SamplingOptions { Seed = 7 }, GuidanceScale = 3f };
            string text = "Hello there. How are you?";
            using var original = TtsModels.Load(TtsModels.Open(false), Model);
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = TtsModels.Synthesizer(original);
            using var b = TtsModels.Synthesizer(packaged);
            var expected = await a.SynthesizeAsync(text, options, TestContext.Current.CancellationToken);
            Assert.True(expected.Audio.Samples.Length > 0 && expected.Audio.Samples.Length % 1920 == 0);
            Assert.All(expected.Audio.Samples.ToArray(), s => Assert.True(float.IsFinite(s) && Math.Abs(s) <= 1f));
            var streamed = new List<float>();
            await foreach (var chunk in a.SynthesizeStreamingAsync(text, options, TestContext.Current.CancellationToken))
            {
                streamed.AddRange(chunk.Samples.Span);
            }

            Assert.Equal(expected.Audio.Samples.Length, streamed.Count);
            double rms = RelativeRms([.. streamed], expected.Audio.Samples.Span);
            ParityReport.Write($"Kyutai TTS streamed vs whole: relative RMS {rms:E2} over {streamed.Count} samples");
            Assert.True(rms < 1e-2, $"streamed audio relative RMS {rms:E2}");
            var actual = await b.SynthesizeAsync(text, options, TestContext.Current.CancellationToken);
            Assert.Equal(expected.Audio.Samples.ToArray(), actual.Audio.Samples.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>
    /// The codec's cost per streamed frame (#1429): the reference's frames (teacher forced) decoded in <see cref="MoshiSpeechSynthesizer.StreamFrames"/> chunks as
    /// <c>SynthesizeStreamingAsync</c> does, with the windowed decode (<c>SHARPLIGHT_MOSHI_WINDOWED_CODEC=1</c>: up to 128 frames of context per chunk) and with the streaming
    /// decoder (from the audio delay on, as the package decodes: one frame per run, and up to <see cref="MoshiSpeechSynthesizer.StreamFrames"/> frames per run, #1435, whose
    /// first and last chunks are partial runs). All against the package's audio; the streaming ones are the package's decode, and equal each other.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Streamed_decode_codec_cost_per_frame(bool gpu)
    {
        RequireFiles();
        using var model = TtsModels.Load(TtsModels.Open(gpu), Model);
        using var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(model);
        var meta = Meta();
        var textTokens = Ints("lm_text_tokens.i32");
        var depthSteps = Ints("depth_steps.i32");
        var depthTokens = Ints("depth_tokens.i32");
        var generation = synthesizer.Start(synthesizer.Entries(meta.GetProperty("text").GetString()!),
            synthesizer.ConditionSum((float)meta.GetProperty("cfg").GetDouble()), synthesizer.VoiceRows(Voice));
        generation.Choose = (t, stream, _) => stream == 0 ? textTokens[2 * t] : depthTokens[(Array.IndexOf(depthSteps, t) * 32) + stream - 1];
        while (generation.Step(TestContext.Current.CancellationToken))
        {
        }

        var expected = Floats("audio.f32");
        int frames = generation.AudioFrames;
        Assert.Equal(expected.Length, frames * synthesizer.FrameSamples);

        (double PerFrame, float[] Audio) Decode(bool windowed, int stepFrames = MoshiSpeechSynthesizer.StreamFrames)
        {
            synthesizer.WindowedCodec = windowed;
            synthesizer.DecodeStepFrames = stepFrames;
            try
            {
                // Compiles the graphs.
                generation.Decode(0, Math.Min(frames, MoshiSpeechSynthesizer.StreamFrames));
                var audio = new List<float>();
                var watch = System.Diagnostics.Stopwatch.StartNew();
                for (int start = 0; start < frames; start += MoshiSpeechSynthesizer.StreamFrames)
                {
                    audio.AddRange(generation.Decode(start, Math.Min(frames, start + MoshiSpeechSynthesizer.StreamFrames)));
                }

                return (watch.Elapsed.TotalMilliseconds / frames, [.. audio]);
            }
            finally
            {
                synthesizer.WindowedCodec = null;
                synthesizer.DecodeStepFrames = MoshiSpeechSynthesizer.StreamFrames;
            }
        }

        var windowed = Decode(windowed: true);
        var single = Decode(windowed: false, stepFrames: 1);
        var streamed = Decode(windowed: false);
        double windowedRms = RelativeRms(windowed.Audio, expected);
        double singleRms = RelativeRms(single.Audio, expected);
        double streamedRms = RelativeRms(streamed.Audio, expected);
        double stepRms = RelativeRms(streamed.Audio, single.Audio);
        ParityReport.Write($"Kyutai TTS streamed decode {(gpu ? "gpu" : "cpu")}, {frames} frames in chunks of {MoshiSpeechSynthesizer.StreamFrames}: windowed "
            + $"{windowed.PerFrame:F2} ms per frame (relative RMS {windowedRms:E2}), streaming one frame per run {single.PerFrame:F2} ms per frame (relative RMS {singleRms:E2}), "
            + $"streaming up to {MoshiSpeechSynthesizer.StreamFrames} frames per run {streamed.PerFrame:F2} ms per frame (relative RMS {streamedRms:E2}, {stepRms:E2} vs one frame per run)");
        Assert.Equal(expected.Length, streamed.Audio.Length);
        Assert.Equal(expected.Length, single.Audio.Length);
        Assert.True(windowedRms < (gpu ? 5e-2 : 1e-2), $"windowed audio relative RMS {windowedRms:E2}");
        Assert.True(singleRms < (gpu ? 5e-2 : 1e-2), $"one-frame streamed audio relative RMS {singleRms:E2}");
        Assert.True(streamedRms < (gpu ? 5e-2 : 1e-2), $"streamed audio relative RMS {streamedRms:E2}");
        Assert.True(stepRms < (gpu ? 5e-2 : 1e-3), $"multi-frame vs one-frame streamed audio relative RMS {stepRms:E2}");
    }

    /// <summary>
    /// The real model (<c>SHARPLIGHT_MOSHI_TTS</c>) as an application calls it: <c>SynthesizeAsync</c> with the default voice and cfg 2, timed after a warm-up synthesis
    /// (the time per 80 ms frame of kept audio, all generation steps and the Mimi decode included), written to <c>tts-tests/kyutai-tts-{cpu|gpu}.wav</c> in the temp folder
    /// for listening, and heard back by whisper.cpp base.en (<c>~/models/whisper.cpp/ggml-base.en.bin</c>).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Real_model_synthesis_is_heard_back_and_timed(bool gpu)
    {
        RequireFiles();
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_MOSHI_TTS") is null, "SHARPLIGHT_MOSHI_TTS names no real Kyutai TTS release");
        string whisper = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");
        TtsModels.Require(whisper);
        var ct = TestContext.Current.CancellationToken;
        var slot = TtsModels.Open(gpu);
        const string text = "The weather is lovely today, so we are going for a long walk in the park. Later we will cook dinner together and watch a movie.";
        AudioBuffer audio;
        double perFrame;
        string? voice;
        using (var model = TtsModels.Load(slot, Model))
        using (var synthesizer = (MoshiSpeechSynthesizer)TtsModels.Synthesizer(model))
        {
            voice = synthesizer.DefaultVoice;
            var options = new SpeechSynthesisOptions { Sampling = new SamplingOptions { Seed = 1 } };
            await synthesizer.SynthesizeAsync("Hello there.", options, ct);
            var watch = System.Diagnostics.Stopwatch.StartNew();
            var result = await synthesizer.SynthesizeAsync(text, options, ct);
            watch.Stop();
            audio = result.Audio;
            perFrame = watch.Elapsed.TotalMilliseconds / (audio.Samples.Length / 1920.0);
        }

        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string wav = Path.Combine(folder, $"kyutai-tts-{(gpu ? "gpu" : "cpu")}.wav");
        WavFile.Write(wav, audio);
        string heard;
        using (var model = TtsModels.Load(slot, whisper))
        using (var recognizer = TtsModels.Recognizer(model))
        {
            heard = (await recognizer.TranscribeAsync(audio, null, ct)).Text;
        }

        static string[] Words(string s) => [.. s.ToLowerInvariant().Split((char[])[' ', '.', ',', '!', '?', ';', ':', '"'], StringSplitOptions.RemoveEmptyEntries)];
        var said = Words(text);
        var heardWords = Words(heard).ToHashSet();
        int matched = said.Count(heardWords.Contains);
        ParityReport.Write($"Kyutai TTS synthesis {(gpu ? "gpu" : "cpu")}: voice {voice}, {audio.Samples.Length / 24000.0:F2} s of audio, {perFrame:F1} ms per 80 ms frame; whisper base.en hears "
            + $"\"{heard.Trim()}\" ({matched} of {said.Length} words); {wav}");
        Assert.All(audio.Samples.ToArray(), s => Assert.True(float.IsFinite(s) && Math.Abs(s) <= 1f));
        Assert.True(matched >= said.Length * 0.8, $"whisper heard \"{heard}\" ({matched} of {said.Length} words)");
    }
}
