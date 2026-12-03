using Sharplight.Audio;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// CLAP's fusion variant (laion/clap-htsat-fused: a global view and three crops of a 29.4 s recording, and a 10 s clip as four equal views) and the unfused
/// laion/larger_clap_* checkpoints against transformers' ClapModel (references: tools/audio-reference/reference_clap_fused.py, crops at the middle start of each third).
/// </summary>
public class ClapFusionTests
{
    private const string Fused = "clap-htsat-fused";
    private static readonly string[] s_labels = ["a person speaking", "a dog barking", "music playing", "a car engine", "silence"];

    public static TheoryData<string, bool> LargerModels()
    {
        var data = new TheoryData<string, bool>();
        foreach (string variant in new[] { "general", "music", "music_and_speech" })
        {
            data.Add(variant, false);
            data.Add(variant, true);
        }

        return data;
    }

    [Fact]
    public void Crop_starts_are_the_middle_of_numpys_array_split_parts()
    {
        // np.array_split(range(101), 3) -> 34, 34, 33 starts; their middle elements.
        Assert.Equal([17, 51, 84], AudioEmbedderClient.CropStarts(101, 3));
        Assert.Equal([0, 1, 2], AudioEmbedderClient.CropStarts(3, 3));
        // Fewer starts than parts: empty parts start at 0.
        Assert.Equal([0, 0, 0], AudioEmbedderClient.CropStarts(1, 3));
        Assert.Equal([0, 1, 0], AudioEmbedderClient.CropStarts(2, 3));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Fused_long_audio_matches_the_reference(bool gpu)
    {
        AudioModels.Require(AudioModels.Model(Fused), AudioModels.Reference("clap_fused_in.f32"), AudioModels.Reference("clap_fused_audio_embed.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Fused));
        using var embedder = AudioModels.Client<IAudioEmbedder>(model);
        var input = new AudioBuffer(AudioModels.Floats("clap_fused_in.f32"), 48000);
        var audio = (await embedder.EmbedAudioAsync(input, new AudioEmbeddingOptions { LongAudio = LongAudioMode.Fusion }, TestContext.Current.CancellationToken)).Embedding;
        double error = AudioModels.RelativeRms(audio.Span, AudioModels.Floats("clap_fused_audio_embed.f32"));
        ParityReport.Write($"clap-htsat-fused {AudioModels.Provider(gpu)}: fused 29.4 s audio embedding relative RMS {error:E2}");
        Assert.True(error < 2e-3, $"fused audio embedding relative RMS {error}");

        var result = await embedder.ClassifyZeroShotAsync(input, s_labels, new AudioClassificationOptions { LongAudio = LongAudioMode.Fusion }, TestContext.Current.CancellationToken);
        CheckLogits(result, AudioModels.Floats("clap_fused_logits.f32"), $"clap-htsat-fused {AudioModels.Provider(gpu)} (29.4 s)");

        // The first clip alone (four equal views) is another embedding.
        var first = (await embedder.EmbedAudioAsync(input, new AudioEmbeddingOptions(), TestContext.Current.CancellationToken)).Embedding;
        Assert.True(AudioModels.RelativeRms(first.Span, audio.Span) > 1e-2);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Fused_short_clip_and_text_match_the_reference(bool gpu)
    {
        AudioModels.Require(AudioModels.Model(Fused), AudioModels.Reference("clap_in.f32"), AudioModels.Reference("clap_fused_short_audio_embed.f32"),
            AudioModels.Reference("clap_fused_text_embed.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Fused));
        using var embedder = AudioModels.Client<IAudioEmbedder>(model);
        var input = new AudioBuffer(AudioModels.Floats("clap_in.f32"), 48000);
        var audio = (await embedder.EmbedAudioAsync(input, new AudioEmbeddingOptions { LongAudio = LongAudioMode.Fusion }, TestContext.Current.CancellationToken)).Embedding;
        double error = AudioModels.RelativeRms(audio.Span, AudioModels.Floats("clap_fused_short_audio_embed.f32"));
        ParityReport.Write($"clap-htsat-fused {AudioModels.Provider(gpu)}: 10 s audio embedding relative RMS {error:E2}");
        Assert.True(error < 2e-3, $"10 s audio embedding relative RMS {error}");
        await CheckText(embedder, "clap_fused_text_embed.f32", $"clap-htsat-fused {AudioModels.Provider(gpu)}");
        var result = await embedder.ClassifyZeroShotAsync(input, s_labels, cancellationToken: TestContext.Current.CancellationToken);
        CheckLogits(result, AudioModels.Floats("clap_fused_short_logits.f32"), $"clap-htsat-fused {AudioModels.Provider(gpu)} (10 s)");
    }

    [Theory]
    [MemberData(nameof(LargerModels))]
    public async Task Larger_clap_matches_the_reference(string variant, bool gpu)
    {
        string name = "larger_clap_" + variant;
        AudioModels.Require(AudioModels.Model(name), AudioModels.Reference("clap_in.f32"), AudioModels.Reference(name + "_audio_embed.f32"),
            AudioModels.Reference(name + "_text_embed.f32"), AudioModels.Reference(name + "_logits.f32"));
        using var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(name));
        using var embedder = AudioModels.Client<IAudioEmbedder>(model);
        var input = new AudioBuffer(AudioModels.Floats("clap_in.f32"), 48000);
        var audio = (await embedder.EmbedAudioAsync(input, new AudioEmbeddingOptions(), TestContext.Current.CancellationToken)).Embedding;
        double error = AudioModels.RelativeRms(audio.Span, AudioModels.Floats(name + "_audio_embed.f32"));
        ParityReport.Write($"{name} {AudioModels.Provider(gpu)}: audio embedding relative RMS {error:E2}");
        Assert.True(error < 2e-3, $"audio embedding relative RMS {error}");
        await CheckText(embedder, name + "_text_embed.f32", $"{name} {AudioModels.Provider(gpu)}");
        var result = await embedder.ClassifyZeroShotAsync(input, s_labels, cancellationToken: TestContext.Current.CancellationToken);
        CheckLogits(result, AudioModels.Floats(name + "_logits.f32"), $"{name} {AudioModels.Provider(gpu)}");
    }

    private static async Task CheckText(IAudioEmbedder embedder, string reference, string label)
    {
        var expected = AudioModels.Floats(reference);
        int dimensions = embedder.Dimensions;
        for (int i = 0; i < s_labels.Length; i++)
        {
            var text = (await embedder.EmbedTextAsync(s_labels[i], new AudioEmbeddingOptions())).Embedding;
            double error = AudioModels.RelativeRms(text.Span, expected.AsSpan(i * dimensions, dimensions));
            ParityReport.Write($"{label}: text embedding '{s_labels[i]}' relative RMS {error:E2}");
            Assert.True(error < 2e-3, $"text embedding '{s_labels[i]}' relative RMS {error}");
        }
    }

    private static void CheckLogits(AudioClassification result, float[] logits, string label)
    {
        // larger_clap_music scores these labels nearly alike (logits within 0.003): compare the top label only where the reference has a clear one.
        var sorted = logits.OrderByDescending(v => v).ToArray();
        if (sorted[0] - sorted[1] > 0.1f)
        {
            Assert.Equal(Array.IndexOf(logits, logits.Max()), result.Top!.Index);
        }

        foreach (var score in result.Predictions)
        {
            ParityReport.Write($"{label}: zero-shot logit '{score.Label}' {score.Logit:F4} vs {logits[score.Index]:F4}");
            Assert.True(Math.Abs(score.Logit - logits[score.Index]) < 0.05f, $"{score.Label}: logit {score.Logit} vs {logits[score.Index]}");
        }
    }
}
