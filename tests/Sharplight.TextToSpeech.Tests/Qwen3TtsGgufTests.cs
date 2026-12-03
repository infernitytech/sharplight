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
using Sharplight.Tests;
using Sharplight.Vision;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// llama.cpp's GGUF pair of Qwen3-TTS 12 Hz 0.6B (b12774's <c>convert_hf_to_gguf.py</c>, <c>--outtype f32</c>: the <c>qwen3tts</c> text model and the
/// <c>qwen3tts_gen</c> mmproj, in <c>~/models/tts/qwen3-tts-gguf</c>; the CustomVoice mmproj through <c>tools/qwen3-tts-gguf/convert_qwen3tts_mmproj.py</c>) against
/// the safetensors import (the same canonical weights: the text rows are the converter's folded projection, the codec's convolutions f16, its snake parameters
/// folded), the qwen_tts package's references of <c>Qwen3TtsTests</c> and llama.cpp's <c>llama-tts</c>, greedy (<c>llamacpp-ref/README.md</c>).
/// </summary>
public class Qwen3TtsGgufTests
{
    private const float NearTie = 0.01f;

    /// <summary>
    /// The top-two margin below which a different choice is no real disagreement (the teacher-forced check's bound). GPU logits differ from the CPU's by up to ~1.6e-2
    /// (#925: Metal's worst top logit error 1.56e-2 vs the reference), so a margin the CPU sees as a near tie can exceed <see cref="NearTie"/> there.
    /// </summary>
    private const float Disagreement = 0.05f;

    private static string Folder => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "tts", "qwen3-tts-gguf");

    private static string Text => Path.Combine(Folder, "qwen3-tts-0.6b-customvoice-f32.gguf");

    private static string Projector => Path.Combine(Folder, "mmproj-qwen3-tts-0.6b-customvoice-f32.gguf");

    private static string BaseText => Path.Combine(Folder, "qwen3-tts-0.6b-base-f32.gguf");

    private static string BaseSafetensors => Path.Combine(Path.GetDirectoryName(TtsModels.Qwen3Tts)!, "Qwen3-TTS-12Hz-0.6B-Base");

    /// <summary>The 1.7B pair of a release ("customvoice", "base", "voicedesign"); the VoiceDesign mmproj through <c>convert_qwen3tts_mmproj.py</c> like CustomVoice's.</summary>
    private static string LargeText(string release) => Path.Combine(Folder, $"qwen3-tts-1.7b-{release}-f32.gguf");

    private static string LargeProjector(string release) => Path.Combine(Folder, $"mmproj-qwen3-tts-1.7b-{release}-f32.gguf");

    private static string LargeSafetensors(string release) => Path.Combine(Path.GetDirectoryName(TtsModels.Qwen3Tts)!, release switch
    {
        "customvoice" => "Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "base" => "Qwen3-TTS-12Hz-1.7B-Base",
        _ => "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    });

    /// <summary>
    /// The qwen_tts reference of the 1.7B CustomVoice model ("ryan", english, with a speaking-style instruction: <c>make_qwen3_tts_reference.py</c>' instruction
    /// argument), laid out as <see cref="TtsModels.Qwen3TtsReference"/>.
    /// </summary>
    private static string LargeReference => Path.Combine(Path.GetDirectoryName(TtsModels.Qwen3Tts)!, "qwen3-tts-ref-1.7b-customvoice");

    private static void RequireFiles() => TtsModels.Require(Text, Projector, Path.Combine(TtsModels.Qwen3Tts, "model.safetensors"));

    private static int[] Ints(string name, string? folder = null) => MemoryMarshal.Cast<byte, int>(File.ReadAllBytes(Path.Combine(folder ?? TtsModels.Qwen3TtsReference, name + ".bin"))).ToArray();

    private static float[] Floats(string name, string? folder = null) => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(folder ?? TtsModels.Qwen3TtsReference, name + ".bin"))).ToArray();

    private static JsonElement Info(string? folder = null) => JsonDocument.Parse(File.ReadAllText(Path.Combine(folder ?? TtsModels.Qwen3TtsReference, "info.json"))).RootElement;

    private static List<int[]> ReferenceFrames(string? folder = null)
    {
        var codes = Ints("codes", folder);
        return [.. Enumerable.Range(0, codes.Length / 16).Select(f => codes.AsSpan(f * 16, 16).ToArray())];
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

    private static string Provider(bool gpu) => gpu ? TestGpu.ProviderName : "cpu";

    private static ModelImporterCatalog Importers => TtsModels.Services.GetRequiredService<ModelImporterCatalog>();

    /// <summary>The text GGUF alone loads with its projector, found beside it.</summary>
    private static TaskModel LoadGguf(bool gpu) => TtsModels.Load(TtsModels.Open(gpu), Text);

    private static string Format(object value) => value is Array array
        ? string.Join(",", array.Cast<object>().Select(v => Convert.ToString(v, CultureInfo.InvariantCulture)))
        : Convert.ToString(value, CultureInfo.InvariantCulture) ?? "";

    [Fact]
    public void The_text_model_finds_its_gen_projector_beside_it()
    {
        RequireFiles();
        Assert.Equal(Projector, Importers.FindCompanions(Text)[AuxiliaryRoles.Mmproj]);
        Assert.Empty(Importers.FindCompanions(Projector));
    }

    /// <summary>
    /// Every canonical weight of the safetensors import (talker, code predictor, codec) has its GGUF counterpart with the same values: the codec's f16 tensors rounded
    /// alike, its snake parameters as the converter folds them; the text rows are the import's text projection of the text embedding. The GGUF lacks the text embedding
    /// and projection (folded), the Mimi encoder's acoustic codebooks beyond the 16 the codec uses and its unused output projections. The hyper-parameters agree but for
    /// the speakers' dialects (no table in the file).
    /// </summary>
    [Fact]
    public void The_gguf_pair_maps_onto_the_safetensors_weights()
    {
        RequireFiles();
        CompareWithSafetensors(Text, TtsModels.Qwen3Tts);
    }

    /// <summary>The voice-cloning (Base) pair: the gen projector also carries the ECAPA speaker encoder and its mel filters.</summary>
    [Fact]
    public void The_base_gguf_pair_maps_onto_the_safetensors_weights()
    {
        RequireFiles();
        TtsModels.Require(BaseText, Path.Combine(BaseSafetensors, "model.safetensors"));
        CompareWithSafetensors(BaseText, BaseSafetensors);
    }

    /// <summary>
    /// The 1.7B pairs: the talker (2048 wide) reaches the 1024-wide code predictor through its projection (<c>a.gen.code.proj_in</c>), the code predictor's
    /// embedding table comes from its embeddings, not its first head. CustomVoice and VoiceDesign read instructions (the text GGUF infers it from the talker width
    /// and the missing speakers), the Base pair does not (its projector has the speaker encoder). The VoiceDesign projector has no speaker encoder.
    /// </summary>
    [Theory]
    [InlineData("customvoice", true)]
    [InlineData("base", false)]
    [InlineData("voicedesign", true)]
    public void The_large_gguf_pairs_map_onto_the_safetensors_weights(string release, bool instructions)
    {
        TtsModels.Require(LargeText(release), LargeProjector(release), Path.Combine(LargeSafetensors(release), "model.safetensors"));
        Assert.Equal(LargeProjector(release), Importers.FindCompanions(LargeText(release))[AuxiliaryRoles.Mmproj]);
        CompareWithSafetensors(LargeText(release), LargeSafetensors(release), (model, codec) =>
        {
            string a = Qwen3TtsAdapter.Architecture + ".";
            Assert.Equal(instructions, model.Metadata[a + "instructions"]);
            Assert.Equal(release == "base", model.Metadata[a + "interleaved_text"]);
            Assert.Contains(a + "code_predictor.projection.weight", model.Weights.Keys);
            Assert.Equal(release == "base", model.Weights.Keys.Any(k => k.StartsWith("speaker_encoder.", StringComparison.Ordinal)));
            Assert.Equal(release == "customvoice", ((Array)model.Metadata[a + "speakers"]).Length > 0);
        });
    }

    private static void CompareWithSafetensors(string text, string safetensors, Action<ModelSource, ModelSource>? check = null)
    {
        var (ggufModel, ggufCodec) = Qwen3TtsAdapter.Combine(Importers.OpenSet(text));
        var (hfModel, hfCodec) = Qwen3TtsAdapter.Combine(Importers.OpenSet(safetensors));
        try
        {
            Assert.Equal(hfModel.Architecture, ggufModel.Architecture);
            Assert.Equal(hfCodec.Architecture, ggufCodec.Architecture);
            var missing = new List<string>();
            int compared = 0;
            int rounded = 0;
            foreach (var (hf, gguf) in new[] { (hfModel, ggufModel), (hfCodec, ggufCodec) })
            {
                foreach (var (name, weight) in hf.Weights)
                {
                    var expected = WeightConversions.ReadFloats(weight);
                    if (name.EndsWith(".alpha", StringComparison.Ordinal) && gguf.Weights.TryGetValue(name + "_exp", out var alpha))
                    {
                        var folded = expected.Select(MathF.Exp).ToArray();
                        Assert.True(RelativeRms(WeightConversions.ReadFloats(alpha), folded) < 1e-6, name);
                    }
                    else if (name.EndsWith(".beta", StringComparison.Ordinal) && gguf.Weights.TryGetValue(name + "_inverse", out var beta))
                    {
                        var folded = expected.Select(v => 1f / (MathF.Exp(v) + 1e-9f)).ToArray();
                        Assert.True(RelativeRms(WeightConversions.ReadFloats(beta), folded) < 1e-6, name);
                    }
                    else if (gguf.Weights.TryGetValue(name, out var other))
                    {
                        Assert.Equal(weight.Shape.Elements(), other.Shape.Elements());
                        var actual = WeightConversions.ReadFloats(other);
                        Assert.Equal(expected.Length, actual.Length);
                        if (!expected.AsSpan().SequenceEqual(actual))
                        {
                            Assert.True(expected.Select(v => (float)(Half)v).SequenceEqual(actual), $"{name} differs (also after rounding to f16)");
                            rounded++;
                        }
                    }
                    else
                    {
                        missing.Add(name);
                        continue;
                    }

                    compared++;
                }
            }

            var unexpected = missing.Where(n => !IsDroppedByTheConverter(n)).ToList();
            ParityReport.Write($"Qwen3-TTS GGUF {Path.GetFileName(text)}: {compared} weights equal the safetensors import's ({rounded} f16-rounded), {missing.Count} not in the GGUF");
            Assert.True(unexpected.Count == 0, "the GGUF pair lacks " + string.Join(", ", unexpected));

            // The folded text rows: the projection of the text embedding (computed in f32 here; the converter's own arithmetic rounds differently).
            var rows = ggufModel.Weights[Qwen3TtsAdapter.Architecture + ".text_rows.weight"];
            var embedding = hfModel.Weights[Qwen3TtsAdapter.Architecture + ".text_embedding.weight"];
            Assert.Equal(embedding.Shape[0].Fixed, rows.Shape[0].Fixed);
            string p = Qwen3TtsAdapter.Architecture + ".text_projection.";
            var fc1 = WeightConversions.ReadFloats(hfModel.Weights[p + "linear_fc1.weight"]);
            var fc1Bias = WeightConversions.ReadFloats(hfModel.Weights[p + "linear_fc1.bias"]);
            var fc2 = WeightConversions.ReadFloats(hfModel.Weights[p + "linear_fc2.weight"]);
            var fc2Bias = WeightConversions.ReadFloats(hfModel.Weights[p + "linear_fc2.bias"]);
            int width = (int)embedding.Shape[1].Fixed;
            double worst = 0;
            foreach (int token in new[] { 0, 13, 198, 9707, 77091, 151643, 151644, 151671, 151672, 151673, (int)embedding.Shape[0].Fixed - 1 })
            {
                var x = WeightConversions.ReadFloats(embedding.RowSlice("row", token, 1));
                var inner = Linear(fc1, fc1Bias, x);
                for (int i = 0; i < inner.Length; i++)
                {
                    inner[i] /= 1f + MathF.Exp(-inner[i]);
                }

                var expected = Linear(fc2, fc2Bias, inner);
                var actual = WeightConversions.ReadFloats(rows.RowSlice("row", token, 1));
                Assert.Equal(expected.Length, actual.Length);
                worst = Math.Max(worst, RelativeRms(actual, expected));
            }

            ParityReport.Write($"Qwen3-TTS GGUF {Path.GetFileName(text)}: text rows vs the projected text embedding, worst relative RMS {worst:E2} (width {width})");
            Assert.True(worst < 1e-2, $"text rows relative RMS {worst:E2}");

            var differences = new List<string>();
            foreach (var (hf, gguf) in new[] { (hfModel, ggufModel), (hfCodec, ggufCodec) })
            {
                foreach (var (key, value) in hf.Metadata.Where(kv => IsComparedKey(kv.Key)))
                {
                    if (!gguf.Metadata.TryGetValue(key, out var other))
                    {
                        differences.Add($"{key}: missing (expected {Format(value)})");
                    }
                    else if (!SameValue(key, hf.Metadata, gguf.Metadata))
                    {
                        differences.Add($"{key}: {Format(other)} (expected {Format(value)})");
                    }
                }
            }

            Assert.True(differences.Count == 0, string.Join("; ", differences));
            check?.Invoke(ggufModel, ggufCodec);
        }
        finally
        {
            ggufModel.DisposeResources();
            ggufCodec.DisposeResources();
            hfModel.DisposeResources();
            hfCodec.DisposeResources();
        }
    }

    // What llama.cpp's converter leaves out: the text embedding and projection (folded into the text rows), and of the codec's Mimi encoder the acoustic codebooks
    // beyond the 15 the 16-code frames use and the quantizers' output projections (encoding never decodes).
    private static bool IsDroppedByTheConverter(string name)
    {
        string a = Qwen3TtsAdapter.Architecture + ".";
        if (name.StartsWith(a + "text_embedding.", StringComparison.Ordinal) || name.StartsWith(a + "text_projection.", StringComparison.Ordinal))
        {
            return true;
        }

        if (name.StartsWith("quantizer.", StringComparison.Ordinal) && name.Contains(".output_proj.", StringComparison.Ordinal))
        {
            return true;
        }

        const string Acoustic = "quantizer.acoustic.layers.";
        return name.StartsWith(Acoustic, StringComparison.Ordinal) && int.Parse(name[Acoustic.Length..name.IndexOf('.', Acoustic.Length)], CultureInfo.InvariantCulture) >= 15;
    }

    private static bool IsComparedKey(string key)
        => (key.StartsWith(Qwen3TtsAdapter.Architecture + ".", StringComparison.Ordinal) || key.StartsWith("decoder.", StringComparison.Ordinal))
           && !key.EndsWith(".speaker_dialects", StringComparison.Ordinal) && !key.EndsWith(".text_hidden_size", StringComparison.Ordinal);

    // Languages and speakers compare as name → id maps (the GGUF lists them in id order); the rest as values.
    private static bool SameValue(string key, IReadOnlyDictionary<string, object> expected, IReadOnlyDictionary<string, object> actual)
    {
        static Dictionary<string, string> Map(IReadOnlyDictionary<string, object> md, string names, string ids)
            => ((Array)md[names]).Cast<object>().Select(Format).Zip(((Array)md[ids]).Cast<object>().Select(Format)).ToDictionary(p => p.First, p => p.Second);

        foreach (string list in new[] { "languages", "language_ids", "speakers", "speaker_ids" })
        {
            if (key.EndsWith("." + list, StringComparison.Ordinal))
            {
                string stem = key[..^list.Length];
                string kind = list.StartsWith("language", StringComparison.Ordinal) ? "language" : "speaker";
                var e = Map(expected, stem + kind + "s", stem + kind + "_ids");
                var g = Map(actual, stem + kind + "s", stem + kind + "_ids");
                return e.Count == g.Count && e.All(kv => g.GetValueOrDefault(kv.Key) == kv.Value);
            }
        }

        string x = Format(expected[key]);
        string y = Format(actual[key]);
        return x == y || (double.TryParse(x, CultureInfo.InvariantCulture, out double dx) && double.TryParse(y, CultureInfo.InvariantCulture, out double dy)
                          && Math.Abs(dx - dy) <= 1e-6 * Math.Max(1, Math.Abs(dx)));
    }

    private static float[] Linear(float[] weight, float[] bias, float[] x)
    {
        var y = new float[weight.Length / x.Length];
        for (int o = 0; o < y.Length; o++)
        {
            double sum = bias[o];
            for (int i = 0; i < x.Length; i++)
            {
                sum += (double)weight[(o * x.Length) + i] * x[i];
            }

            y[o] = (float)sum;
        }

        return y;
    }

    [Fact]
    public void The_text_model_alone_names_the_missing_projector()
    {
        RequireFiles();
        string folder = Path.Combine(Path.GetTempPath(), $"qwen3tts-gguf-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string alone = Path.Combine(folder, Path.GetFileName(Text));
            File.CreateSymbolicLink(alone, Text);
            var error = Assert.ThrowsAny<NotSupportedException>(() => TtsModels.Load(TtsModels.Open(false), alone).Dispose());
            Assert.Contains("qwen3tts_gen", error.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    /// <summary>
    /// The CustomVoice cases against the qwen_tts references: "0.6b" (the GGUF pair, no instructions), "1.7b" (the GGUF pair with a speaking-style instruction),
    /// "1.7b-safetensors" (the same reference on the safetensors import, which tells the GGUF mapping's share of an error from the model's).
    /// </summary>
    private static (string Model, string Reference) CustomVoiceCase(string @case)
    {
        var (model, reference) = @case switch
        {
            "0.6b" => (Text, TtsModels.Qwen3TtsReference),
            "1.7b" => (LargeText("customvoice"), LargeReference),
            _ => (LargeSafetensors("customvoice"), LargeReference),
        };
        switch (@case)
        {
            case "0.6b":
                RequireFiles();
                break;
            case "1.7b":
                TtsModels.Require(model, LargeProjector("customvoice"));
                break;
            default:
                TtsModels.Require(Path.Combine(model, "model.safetensors"));
                break;
        }

        return (model, reference);
    }

    /// <summary>The GGUF pair's tokens, voices, languages, instruction and prompt rows are the reference's (the prompt within the folded text rows' rounding).</summary>
    [Theory]
    [InlineData("0.6b")]
    [InlineData("1.7b")]
    [InlineData("1.7b-safetensors")]
    public void Prompt_matches_the_reference(string @case)
    {
        var (path, folder) = CustomVoiceCase(@case);
        TtsModels.Require(Path.Combine(folder, "prompt.bin"));
        using var model = TtsModels.Load(TtsModels.Open(false), path);
        using var synthesizer = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(model);
        Assert.Contains("ryan", synthesizer.Voices);
        Assert.Contains("english", synthesizer.Languages);
        var info = Info(folder);
        string? instruction = info.TryGetProperty("instruction", out var i) ? i.GetString() : null;
        Assert.Equal(@case != "0.6b", synthesizer.AcceptsInstructions);
        string text = info.GetProperty("text").GetString()!;
        Assert.Equal(info.GetProperty("input_ids").EnumerateArray().Select(v => v.GetInt32()), synthesizer.TokensFor(text));
        var prompt = synthesizer.PromptFor(text, info.GetProperty("speaker").GetString(), info.GetProperty("language").GetString(), instruction);
        var reference = Floats("prompt", folder);
        Assert.Equal(reference.Length, prompt.Length);
        double error = RelativeRms(prompt, reference);
        ParityReport.Write($"Qwen3-TTS GGUF prompt rows ({@case}): {info.GetProperty("prompt_rows").GetInt32()} rows, relative RMS {error:E2}");
        Assert.True(error < 1e-2, $"relative RMS {error:E2}");
    }

    /// <summary>
    /// Along the reference's frames the GGUF pair's talker and code predictor choose the reference's codes unless its margin is small, and greedy decoding follows the
    /// reference's frames up to its first near tie.
    /// </summary>
    [Theory]
    [InlineData("0.6b", false)]
    [InlineData("0.6b", true)]
    [InlineData("1.7b", false)]
    [InlineData("1.7b-safetensors", false)]
    public void Logits_and_greedy_frames_match_the_reference(string @case, bool gpu)
    {
        var (path, folder) = CustomVoiceCase(@case);
        TtsModels.Require(Path.Combine(folder, "codes.bin"));
        using var model = TtsModels.Load(TtsModels.Open(gpu), path);
        using var synthesizer = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(model);
        var info = Info(folder);
        string text = info.GetProperty("text").GetString()!;
        var options = new SpeechSynthesisOptions
        {
            Voice = info.GetProperty("speaker").GetString(), Language = info.GetProperty("language").GetString(), TextNormalizer = Sharplight.Speech.Normalization.TextNormalizers.None,
            Instructions = info.TryGetProperty("instruction", out var i) ? i.GetString() : null,
            Sampling = new SamplingOptions { Temperature = 0f, RepetitionPenalty = 1.05f, RepetitionWindow = 8192 },
        };
        var frames = ReferenceFrames(folder);
        var top2 = Ints("top2_ids", folder);
        var top2Values = Floats("top2_values", folder);
        var predictorTop2 = Ints("cp_top2_ids", folder);
        var predictorValues = Floats("cp_top2_values", folder);
        int step = 0;
        int hard = 0;
        int predictorHard = 0;
        double worst = 0;
        foreach (var _ in synthesizer.GenerateFrames(text, options, CancellationToken.None, frames, (logits, predictor) =>
        {
            var masked = logits.ToArray();
            if (Sampler.ArgMax(masked) != top2[2 * step] && top2Values[2 * step] - top2Values[(2 * step) + 1] > Disagreement)
            {
                hard++;
            }

            worst = Math.Max(worst, Math.Abs(masked[top2[2 * step]] - top2Values[2 * step]));
            for (int g = 0; g < predictor.Count; g++)
            {
                int row = (step * 15) + g;
                if (Sampler.ArgMax(predictor[g]) != predictorTop2[2 * row] && predictorValues[2 * row] - predictorValues[(2 * row) + 1] > Disagreement)
                {
                    predictorHard++;
                }

                worst = Math.Max(worst, Math.Abs(predictor[g][predictorTop2[2 * row]] - predictorValues[2 * row]));
            }

            step++;
        }))
        {
        }

        Assert.Equal(frames.Count + 1, step);
        ParityReport.Write($"Qwen3-TTS GGUF {Provider(gpu)} ({@case}): teacher forced over {frames.Count} frames, talker disagreements {hard}, code predictor {predictorHard}, worst top logit error {worst:E2}");
        Assert.Equal(0, hard);
        Assert.Equal(0, predictorHard);
        Assert.True(worst < 0.1, $"worst top logit error {worst:E2}");

        var greedy = synthesizer.GenerateFrames(text, options, CancellationToken.None).ToList();
        int same = 0;
        while (same < Math.Min(greedy.Count, frames.Count) && greedy[same].SequenceEqual(frames[same]))
        {
            same++;
        }

        int tie = 0;
        while (tie < frames.Count && top2Values[2 * tie] - top2Values[(2 * tie) + 1] >= NearTie
               && Enumerable.Range(0, 15).All(g => predictorValues[2 * ((tie * 15) + g)] - predictorValues[(2 * ((tie * 15) + g)) + 1] >= NearTie))
        {
            tie++;
        }

        ParityReport.Write($"Qwen3-TTS GGUF {Provider(gpu)} ({@case}): greedy frames {greedy.Count} (reference {frames.Count}), identical prefix {same}, first reference near tie at frame {tie}");
        Assert.True(same >= tie, $"greedy frames diverge at {same}, before the reference's first near tie at {tie}");
    }

    /// <summary>The GGUF codec (f16 convolutions, folded snake parameters) decodes the reference's frames to the package's audio.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Decoded_audio_of_the_reference_frames_matches(bool gpu)
    {
        RequireFiles();
        TtsModels.Require(Path.Combine(TtsModels.Qwen3TtsReference, "audio.bin"));
        using var model = LoadGguf(gpu);
        using var synthesizer = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(model);
        var audio = synthesizer.Decode(ReferenceFrames(), TestContext.Current.CancellationToken);
        var reference = Floats("audio");
        Assert.Equal(reference.Length, audio.Samples.Length);
        double error = RelativeRms(audio.Samples.Span, reference);
        ParityReport.Write($"Qwen3-TTS GGUF codec {Provider(gpu)}: relative RMS {error:E2}");
        Assert.True(error < 1e-2, $"relative RMS {error:E2}");
    }

    /// <summary>
    /// Greedy (talker at temperature 0, code predictor top-1, no repetition penalty, 64 frames) the GGUF pair generates llama.cpp's <c>llama-tts</c> frames (f32 KV
    /// cache; the codes as a local build of b12774 logs them, <c>llamacpp-ref/README.md</c>) and decodes them to its audio. "custom": the CustomVoice pair without a
    /// speaker (llama.cpp has no built-in voices for qwen3tts: its prompt is the "ryan" prompt without the speaker row). "clone": the Base pair cloning
    /// <c>ryan-reference.wav</c> (the qwen_tts reference audio) with its transcript, the text prefilled whole as llama.cpp does (<see cref="Qwen3TtsSynthesizer.InterleavedText"/>
    /// off): the speaker encoder's embedding and the Mimi encoder's reference frames go into the prompt. Greedy decoding of these 0.6B models settles into near
    /// silence in both engines; the frames before it carry the comparison.
    /// </summary>
    [Theory]
    [InlineData("custom", false)]
    [InlineData("custom", true)]
    [InlineData("clone", false)]
    [InlineData("clone", true)]
    public void Greedy_frames_match_llama_tts(string @case, bool gpu)
    {
        RequireFiles();
        bool clone = @case == "clone";
        string stem = clone ? "base-clone-greedy-64" : "novoice-english-greedy-64";
        string codes = Path.Combine(Folder, "llamacpp-ref", stem + ".codes.txt");
        string wav = Path.Combine(Folder, "llamacpp-ref", stem + ".wav");
        string recording = Path.Combine(Folder, "llamacpp-ref", "ryan-reference.wav");
        TtsModels.Require(codes, wav, recording, BaseText);
        var expected = File.ReadAllLines(codes).Where(l => l.Length > 0)
            .Select(l => l.Split(' ').Select(v => int.Parse(v, CultureInfo.InvariantCulture)).ToArray()).ToList();
        using var model = TtsModels.Load(TtsModels.Open(gpu), clone ? BaseText : Text);
        using var synthesizer = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(model);
        var options = new SpeechSynthesisOptions
        {
            Language = "english", TextNormalizer = Sharplight.Speech.Normalization.TextNormalizers.None, Sampling = new SamplingOptions { Temperature = 0f, RepetitionPenalty = 1f },
        };
        Qwen3TtsPrompt prompt;
        if (clone)
        {
            synthesizer.InterleavedText = false;
            options = options with { Voice = SpeechVoice.FromRecording(WavFile.Read(recording), "Hello! This is a test of the speech synthesis.")};
            prompt = synthesizer.BuildPrompt("Good morning. The weather is nice today, isn't it?", options, TestContext.Current.CancellationToken);
        }
        else
        {
            // Rows: 3 role rows, 4 control rows (think, think_bos, language, think_eos), the speaker's row, ...
            const int SpeakerRow = 7;
            prompt = synthesizer.BuildPrompt("Hello! This is a test of the speech synthesis.", options with { Voice = "ryan" }, reference: null);
            int h = (int)model.Definition.Weights["token_embedding.weight"].Shape[1].Fixed;
            prompt = prompt with { Rows = [.. prompt.Rows.Take(SpeakerRow * h), .. prompt.Rows.Skip((SpeakerRow + 1) * h)] };
        }

        // The code predictor's top-two margin of every code (groups 1-15) along the generated frames.
        var margins = new List<float[]>();
        var frames = synthesizer.GenerateFrames(prompt, options, TestContext.Current.CancellationToken, observe: (_, predictor) =>
            margins.Add([.. predictor.Select(l => l.Max() - l.OrderDescending().ElementAt(1))])).Take(expected.Count).ToList();
        int same = 0;
        while (same < Math.Min(frames.Count, expected.Count) && frames[same].SequenceEqual(expected[same]))
        {
            same++;
        }

        int firstCodes = 0;
        while (firstCodes < Math.Min(frames.Count, expected.Count) && frames[firstCodes][0] == expected[firstCodes][0])
        {
            firstCodes++;
        }

        // Where the frames part, the first differing code must be one the code predictor nearly ties on (both engines then follow different but equally likely paths).
        float divergenceMargin = 0;
        string divergence = "";
        if (same < Math.Min(frames.Count, expected.Count))
        {
            int g = Enumerable.Range(0, 16).First(i => frames[same][i] != expected[same][i]);
            divergenceMargin = g == 0 ? float.PositiveInfinity : margins[same][g - 1];
            divergence = $", first difference in frame {same} code {g}: {frames[same][g]} vs {expected[same][g]}, top-two margin {divergenceMargin:F4}";
        }

        var all = new List<int[]>(prompt.ReferenceFrames);
        all.AddRange(frames);
        var audio = synthesizer.DecodeAfter(all, prompt.ReferenceFrames.Count, TestContext.Current.CancellationToken).Samples.ToArray();
        var reference = WavFile.Read(wav).Samples.ToArray();
        int n = Math.Min(audio.Length, reference.Length);
        double error = RelativeRms(audio.AsSpan(0, n), reference.AsSpan(0, n));
        double level = Math.Sqrt(reference.Average(v => (double)v * v));
        ParityReport.Write($"Qwen3-TTS GGUF {Provider(gpu)} vs llama-tts greedy, {@case}: {frames.Count} frames (llama.cpp {expected.Count}), identical frames {same}, identical first codes "
            + $"{firstCodes}; audio {audio.Length} samples (llama.cpp {reference.Length}), relative RMS {error:E2} at RMS level {20 * Math.Log10(level + 1e-12):F0} dB{divergence}");
        Assert.Equal(expected.Count, frames.Count);
        Assert.Equal(expected.Count, firstCodes);
        // On a GPU the margin of the code where the engines part moves by the device's logit error (Metal: 0.0012 on the CPU -> 0.0114, the same codes chosen).
        Assert.True(same == expected.Count || divergenceMargin < (gpu ? Disagreement : NearTie), $"frames part at {same} on a margin of {divergenceMargin:F4}");
        Assert.Equal(reference.Length, audio.Length);
    }

    /// <summary>The pair converted to one <c>.slm</c> package (the projector as auxiliary) generates the same greedy frames as the GGUF files.</summary>
    [Fact]
    public void Package_of_the_pair_generates_the_same_frames()
    {
        RequireFiles();
        string folder = Path.Combine(Path.GetTempPath(), "tts-tests");
        Directory.CreateDirectory(folder);
        string path = Path.Combine(folder, $"qwen3tts-gguf-{Guid.NewGuid():N}.slm");
        try
        {
            TtsModels.Services.GetRequiredService<PackageTools>().Convert(Text, path, null, [new(AuxiliaryRoles.Mmproj, Projector)], cancellationToken: TestContext.Current.CancellationToken);
            using var original = LoadGguf(false);
            using var packaged = TtsModels.Load(TtsModels.Open(false), path);
            using var a = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(original);
            using var b = (Qwen3TtsSynthesizer)TtsModels.Synthesizer(packaged);
            Assert.Equal(a.Voices, b.Voices);
            var options = new SpeechSynthesisOptions { Voice = "vivian", Language = "english", Sampling = new SamplingOptions { Temperature = 0f } };
            var expected = a.GenerateFrames("Hello there.", options, CancellationToken.None).Take(8).ToList();
            var actual = b.GenerateFrames("Hello there.", options, CancellationToken.None).Take(8).ToList();
            Assert.Equal(expected.Count, actual.Count);
            for (int i = 0; i < expected.Count; i++)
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
