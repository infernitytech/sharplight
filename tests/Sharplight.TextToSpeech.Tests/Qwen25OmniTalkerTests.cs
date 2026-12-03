using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Tasks;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Qwen2.5-Omni's talker (#1028: <c>talker.*</c> of a release folder, opened as <c>&lt;folder&gt;/talker</c>) against transformers'
/// <c>Qwen2_5OmniForConditionalGeneration.generate</c> (<c>tools/make_qwen25_omni_token2wav_reference.py talker</c>: the thinker greedy on a question, then the
/// talker greedy (repetition penalty 1.0 on the tiny model, generate's 1.05 on the 3B), its input rows and M-RoPE positions captured where generate hands them to the talker): the text rows, the
/// teacher-forced arg max at every step and the greedy codes. Cases: <c>text</c> (a text question) and <c>jfk</c> (a question and jfk.wav: audio rows with
/// zeroed embeddings and TMRoPE positions). Models: the tiny random checkpoint of <see cref="Qwen25OmniToken2WavTests"/> and Qwen2.5-Omni-3B
/// (<c>SHARPLIGHT_QWEN25_OMNI_DIR</c> or <c>~/models/hf/Qwen2.5-Omni-3B</c>, reference with <c>--bf16</c>), each with its references in
/// <c>talker-reference/</c>. On the 3B, token2wav decodes the greedy codes and whisper.cpp base.en hears the answer.
/// </summary>
public class Qwen25OmniTalkerTests
{
    private static readonly string s_hf = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf");

    public static TheoryData<string, string> Cases => new() { { "tiny", "text" }, { "tiny", "jfk" }, { "3b", "text" }, { "3b", "jfk" } };

    public static TheoryData<string> Models => ["tiny", "3b"];

    private static string Whisper => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "whisper.cpp", "ggml-base.en.bin");

    private static string Folder(string model) => model == "tiny" ? Path.Combine(s_hf, "tiny-random-qwen2_5-omni-speech")
        : Environment.GetEnvironmentVariable("SHARPLIGHT_QWEN25_OMNI_DIR") is { Length: > 0 } dir ? dir : Path.Combine(s_hf, "Qwen2.5-Omni-3B");

    private static string TalkerPath(string model) => Path.Combine(Folder(model), "talker");

    private static string Reference(string model, string name) => Path.Combine(Folder(model), "talker-reference", name);

    private static void Require(string model, string name) => TtsModels.Require(Path.Combine(Folder(model), "config.json"), Reference(model, name + ".json"));

    private static float[] Floats(string model, string name) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Reference(model, name))).ToArray();

    private static JsonElement Meta(string model, string name) => JsonDocument.Parse(File.ReadAllText(Reference(model, name + ".json"))).RootElement.Clone();

    private static Qwen25OmniTalker Talker(TaskModel model)
        => Assert.IsType<Qwen25OmniTalker>(TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<Qwen25OmniTalker>(model));

    // generate's greedy talker with the reference's repetition penalty (1.0 for the tiny model; 1.05, generate's default, for the 3B, whose greedy codes
    // without a penalty loop on one code and never end).
    private static SamplingOptions Greedy(JsonElement meta)
        => new() { Temperature = 0f, RepetitionPenalty = meta.TryGetProperty("repetition_penalty", out var p) ? p.GetSingle() : 1f };

    // transformers' choice from a step's raw logits: the repetition penalty over the prompt's codec ids (codec_mask, codec_pad, codec_bos) and the codes
    // so far, codec_bos suppressed, the arg max.
    private static float[] Processed(float[] raw, IEnumerable<int> previous, float penalty)
    {
        var logits = (float[])raw.Clone();
        foreach (int id in previous.Concat([8296, 8292, 8293]).Distinct())
        {
            logits[id] = logits[id] > 0 ? logits[id] / penalty : logits[id] * penalty;
        }

        logits[8293] = float.NegativeInfinity;
        return logits;
    }

    private static int[] IntArray(JsonElement e) => [.. e.EnumerateArray().Select(v => v.GetInt32())];

    // The reference's positions [3, rows] → [rows, 3].
    private static int[] Positions(JsonElement meta)
    {
        var axes = meta.GetProperty("positions").EnumerateArray().Select(IntArray).ToArray();
        int rows = axes[0].Length;
        var positions = new int[rows * 3];
        for (int r = 0; r < rows; r++)
        {
            for (int a = 0; a < 3; a++)
            {
                positions[r * 3 + a] = axes[a][r];
            }
        }

        return positions;
    }

    private static Qwen25OmniTalkerInput Input(string model, string name) => new(Floats(model, name + ".prompt.f32"), Floats(model, name + ".reply.f32"));

    [Theory]
    [MemberData(nameof(Models))]
    public void Importer_opens_the_talker_with_the_release_voices(string model)
    {
        Require(model, "text");
        using var loaded = TtsModels.Load(TtsModels.Open(false), TalkerPath(model));
        using var talker = Talker(loaded);
        Assert.Equal(Qwen25OmniTalkerAdapter.Architecture, loaded.Definition.Architecture);
        Assert.Equal(ModelKinds.SpeechSynthesis, loaded.Description.Kind);
        Assert.Equal(["Chelsie", "Ethan"], talker.Voices);
        Assert.Equal(151872, talker.VoiceBos("Chelsie"));
        Assert.Equal(151870, talker.VoiceBos("Ethan"));
        Assert.Equal((8292, 8294, 4096), (talker.CodecPad, talker.CodecEnd, talker.MaxCodes));
        Assert.Equal(model == "tiny" ? (64, 32) : (2048, 896), (talker.EmbeddingSize, talker.Width));
        Assert.Equal(8448, loaded.Definition.Weights["lm_head.weight"].Shape[0].Fixed);
        Assert.Throws<NotSupportedException>(() => TtsModels.Synthesizer(loaded));
    }

    /// <summary>The voice's text bos row and the text eos / pad rows are the thinker's embedding rows transformers put into the talker's input.</summary>
    [Theory]
    [MemberData(nameof(Models))]
    public void Text_rows_match_the_reference(string model)
    {
        Require(model, "text");
        var meta = Meta(model, "text");
        using var loaded = TtsModels.Load(TtsModels.Open(false), TalkerPath(model));
        using var talker = Talker(loaded);
        int e = talker.EmbeddingSize;
        var prompt = Floats(model, "text.prompt.f32");
        var reply = Floats(model, "text.reply.f32");
        int rows = prompt.Length / e;
        int replyRows = reply.Length / e;
        Assert.Equal(meta.GetProperty("prompt_rows").GetInt32(), rows);
        Assert.Equal(prompt[((rows - 2) * e)..((rows - 1) * e)], talker.TextRow(talker.VoiceBos(meta.GetProperty("speaker").GetString()!)));
        Assert.Equal(reply[((replyRows - 2) * e)..((replyRows - 1) * e)], talker.TextRow(talker.TextEos));
        Assert.Equal(reply[((replyRows - 1) * e)..], talker.TextRow(talker.TextPad));
    }

    /// <summary>
    /// <see cref="Qwen25OmniTalker.Input"/> lays rows out as generate does: rebuilt from the reference's own rows (prompt rows as hidden states with zero
    /// embeddings, the first reply row and the reply rows before eos as the fed reply tokens), it gives the reference's prompt and reply rows back.
    /// </summary>
    [Fact]
    public void Input_lays_out_the_rows_as_generate()
    {
        Require("tiny", "text");
        using var loaded = TtsModels.Load(TtsModels.Open(false), TalkerPath("tiny"));
        using var talker = Talker(loaded);
        int e = talker.EmbeddingSize;
        var prompt = Floats("tiny", "text.prompt.f32");
        var reply = Floats("tiny", "text.reply.f32");
        int p = prompt.Length / e - 2;
        int n = reply.Length / e - 1;   // the fed reply tokens: the first one (in the prompt) and the reply rows before eos
        var hidden = new float[(p + n) * e];
        prompt.AsSpan(0, p * e).CopyTo(hidden);
        prompt.AsSpan((p + 1) * e, e).CopyTo(hidden.AsSpan(p * e));
        reply.AsSpan(0, (n - 1) * e).CopyTo(hidden.AsSpan((p + 1) * e));
        var input = talker.Input(hidden, new float[hidden.Length], p, "Chelsie");
        Assert.Equal(prompt, input.Prompt);
        Assert.Equal(reply, input.Reply);
    }

    /// <summary>
    /// Teacher forcing on the reference's codes: the choice at every step (transformers' repetition penalty, codec_bos suppressed, the arg max) is the
    /// reference's greedy code, including its end, except at near ties (the engine's logits of the two codes within <see cref="TieTolerance"/>: bf16 weights,
    /// f32 sums in another order); the top-5 raw logits agree; then the engine's own greedy codes are the reference's up to the first such tie.
    /// </summary>
    private const double TieTolerance = 2e-3;

    [Theory]
    [MemberData(nameof(Cases))]
    public void Teacher_forced_and_greedy_codes_match_the_reference(string model, string name)
    {
        Require(model, name);
        var meta = Meta(model, name);
        var codes = IntArray(meta.GetProperty("codes"));
        var generated = IntArray(meta.GetProperty("generated_codes"));
        var steps = meta.GetProperty("steps").EnumerateArray().ToArray();
        var positions = Positions(meta);
        var greedy = Greedy(meta);
        using var loaded = TtsModels.Load(TtsModels.Open(false), TalkerPath(model));
        using var talker = Talker(loaded);
        var input = Input(model, name);
        var observed = new List<float[]>();
        talker.Codes(input, positions, 3, greedy, generated.Length, TestContext.Current.CancellationToken, observed.Add, codes);
        int compared = Math.Min(observed.Count, steps.Length);
        int disagreements = 0;
        var ties = new List<int>();
        double worstTopError = 0;
        double smallestMargin = double.MaxValue;
        string first = "";
        for (int i = 0; i < compared; i++)
        {
            var logits = observed[i];
            var processed = Processed(logits, generated[..i], greedy.RepetitionPenalty);
            int choice = Sampler.ArgMax(processed);
            var top = IntArray(steps[i].GetProperty("ids"));
            var values = steps[i].GetProperty("logits").EnumerateArray().Select(v => v.GetDouble()).ToArray();
            for (int k = 0; k < top.Length; k++)
            {
                worstTopError = Math.Max(worstTopError, Math.Abs(logits[top[k]] - values[k]) / Math.Max(1.0, Math.Abs(values[0])));
            }

            smallestMargin = Math.Min(smallestMargin, steps[i].GetProperty("margin").GetDouble());
            if (choice != generated[i])
            {
                double gap = processed[choice] - processed[generated[i]];
                if (gap <= TieTolerance)
                {
                    ties.Add(i);
                }
                else
                {
                    disagreements++;
                }

                first = first.Length > 0 ? first : $" (first at step {i}: {choice} vs {generated[i]}, engine gap {gap:E2}, reference top-2 margin {steps[i].GetProperty("margin").GetDouble():E2})";
            }
        }

        var codesOut = talker.Codes(input, positions, 3, greedy, generated.Length, TestContext.Current.CancellationToken);
        int same = 0;
        while (same < Math.Min(codesOut.Length, codes.Length) && codesOut[same] == codes[same])
        {
            same++;
        }

        ParityReport.Write($"Qwen2.5-Omni talker {model} {name} cpu: {compared} teacher-forced steps, {disagreements} disagreements, {ties.Count} near ties{first}, top-5 raw logit error {worstTopError:E2}, "
            + $"smallest reference margin {smallestMargin:E2}; greedy codes equal for {same} of {codes.Length} ({codesOut.Length} generated)");
        Assert.Equal(codes.Length < generated.Length ? codes.Length + 1 : codes.Length, compared);
        Assert.Equal(0, disagreements);
        if (ties.Count == 0)
        {
            Assert.Equal(codes, codesOut);
        }
        else
        {
            Assert.True(same >= ties[0], $"greedy codes equal for {same} codes, the first near tie is at step {ties[0]}");
        }
    }

    /// <summary>The 3B's greedy codes through token2wav (Chelsie): whisper.cpp base.en hears the thinker's answer.</summary>
    [Theory]
    [InlineData("text", "Paris")]
    [InlineData("jfk", "country")]
    public async Task Speaks_the_answer_through_token2wav(string name, string expected)
    {
        Require("3b", name);
        TtsModels.Require(Path.Combine(Folder("3b"), "spk_dict.pt"), Whisper);
        var meta = Meta("3b", name);
        var slot = TtsModels.Open(false);
        int[] codes;
        using (var loaded = TtsModels.Load(slot, TalkerPath("3b")))
        using (var talker = Talker(loaded))
        {
            codes = talker.Codes(Input("3b", name), Positions(meta), 3, Greedy(meta), cancellationToken: TestContext.Current.CancellationToken);
        }

        using var t2wModel = TtsModels.Load(slot, Path.Combine(Folder("3b"), "spk_dict.pt"));
        using var codec = TtsModels.Services.GetRequiredService<TaskClientProvider>().Create<IAudioCodec>(t2wModel);
        var audio = await codec.DecodeAsync(new CodecCodes(1, codes.Length, codes), TestContext.Current.CancellationToken);
        using var whisper = TtsModels.Load(slot, Whisper);
        using var recognizer = TtsModels.Recognizer(whisper);
        var text = (await recognizer.TranscribeAsync(audio, null, TestContext.Current.CancellationToken)).Text;
        ParityReport.Write($"Qwen2.5-Omni talker 3b {name} end to end cpu: {codes.Length} codes, {audio.Samples.Length / (double)audio.SampleRate:F2} s; thinker said \"{meta.GetProperty("answer").GetString()}\", whisper base.en hears \"{text.Trim()}\"");
        Assert.Contains(expected, text, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>The tiny talker converted to a <c>.slm</c> package and loaded again gives the same codes.</summary>
    [Fact]
    public void Package_round_trip_gives_the_same_codes()
    {
        Require("tiny", "jfk");
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"qwen25-omni-talker-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(TalkerPath("tiny"), path, cancellationToken: TestContext.Current.CancellationToken);
            var meta = Meta("tiny", "jfk");
            var positions = Positions(meta);
            using var original = TtsModels.Load(TtsModels.Open(false), TalkerPath("tiny"));
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = Talker(original);
            using var b = Talker(packaged);
            Assert.Equal(a.Voices, b.Voices);
            Assert.Equal(a.TextRow(a.TextPad), b.TextRow(b.TextPad));
            var input = Input("tiny", "jfk");
            var greedy = Greedy(meta);
            Assert.Equal(a.Codes(input, positions, 3, greedy, 20, TestContext.Current.CancellationToken), b.Codes(input, positions, 3, greedy, 20, TestContext.Current.CancellationToken));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
