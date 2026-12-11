using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Speech;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// SpeechBrain's ECAPA-TDNN VoxLingua107 language identifier (#2872) against SpeechBrain 1.1.2 (tools/audio-reference/reference_voxlingua107.py): the same top
/// language and close probabilities on six clips (SpeechBrain itself takes the Czech clip for Slovak and the Russian one for Belarusian), and the
/// candidate restriction.
/// </summary>
public class SpokenLanguageIdentificationTests
{
    private const string Model = "lang-id-voxlingua107-ecapa";
    private const string Reference = "voxlingua107_reference.json";

    [Theory]
    [InlineData(false, "jfk")]
    [InlineData(false, "librivox-rotkaeppchen-de")]
    [InlineData(false, "fleurs-fr-1913-cut")]
    [InlineData(false, "fleurs-pl-1768-cut")]
    [InlineData(false, "fleurs-cs-1970-cut")]
    [InlineData(false, "gigaam-example-ru")]
    [InlineData(true, "jfk")]
    [InlineData(true, "fleurs-cs-1970-cut")]
    public async Task The_languages_match_the_reference(bool gpu, string clip)
    {
        var (model, identifier, audio, expected) = Open(gpu, clip);
        using var __ = model;
        using var _ = identifier;
        var result = await identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { TopK = 0 }, TestContext.Current.CancellationToken);

        Assert.Equal(107, result.Languages.Count);
        int best = Array.IndexOf(expected, expected.Max());
        Assert.Equal(identifier.Languages[best], result.Language);
        var probabilities = new float[107];
        foreach (var score in result.Languages)
        {
            probabilities[score.Index] = score.Score;
        }

        float worst = probabilities.Select((p, i) => MathF.Abs(p - MathF.Exp(expected[i]))).Max();
        ParityReport.Write($"voxlingua107 {AudioModels.Provider(gpu)} {clip}: {result.Language} {result.Probability:F4} (reference {MathF.Exp(expected[best]):F4}), "
            + $"largest probability difference {worst:E2}");
        Assert.True(worst < 0.01f, $"largest probability difference {worst}");
    }

    [Fact]
    public async Task Candidates_restrict_and_renormalize_the_answer_in_their_own_spelling()
    {
        var (model, identifier, audio, expected) = Open(false, "gigaam-example-ru");
        using var __ = model;
        using var _ = identifier;
        string[] candidates = ["en-US", "German", "ru-RU", "uk", "xx"];
        var result = await identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { Candidates = candidates, TopK = 0 }, TestContext.Current.CancellationToken);

        Assert.Equal("ru-RU", result.Language);
        Assert.Equal(["ru-RU", "uk", "en-US", "German"], result.Languages.Select(l => l.Label).Take(2).Concat(result.Languages.Skip(2).Select(l => l.Label).Order()));
        Assert.Equal(1f, result.Languages.Sum(l => l.Score), 4);
        string[] codes = ["en", "de", "ru", "uk"];
        double total = codes.Sum(c => Math.Exp(expected[identifier.Languages.ToList().IndexOf(c)]));
        double reference = Math.Exp(expected[identifier.Languages.ToList().IndexOf("ru")]) / total;
        Assert.Equal(reference, result.Probability, 0.01);

        await Assert.ThrowsAsync<ArgumentException>(() => identifier.IdentifyAsync(audio, new SpokenLanguageIdentificationOptions { Candidates = ["xx"] },
            TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task A_package_identifies_like_the_checkpoint()
    {
        var (model, identifier, audio, _) = Open(false, "librivox-rotkaeppchen-de");
        using var __ = model;
        using var _ = identifier;
        string path = Path.Combine(Path.GetTempPath(), $"voxlingua107-{Guid.NewGuid():N}.slm");
        try
        {
            AudioModels.Services.GetRequiredService<PackageTools>().Convert(AudioModels.Model(Model), path, cancellationToken: TestContext.Current.CancellationToken);
            Assert.Equal(ModelKinds.SpokenLanguageIdentification, ModelPackage.Inspect(path).Definition.Description.Kind);
            using var packaged = AudioModels.Load(AudioModels.Open(gpu: false), path);
            using var again = AudioModels.Client<ISpokenLanguageIdentifier>(packaged);
            Assert.Equal(identifier.Languages, again.Languages);
            var options = new SpokenLanguageIdentificationOptions { TopK = 0 };
            var expected = await identifier.IdentifyAsync(audio, options, TestContext.Current.CancellationToken);
            var actual = await again.IdentifyAsync(audio, options, TestContext.Current.CancellationToken);
            Assert.Equal(expected.Languages, actual.Languages);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static (Tasks.TaskModel Model, ISpokenLanguageIdentifier Identifier, AudioBuffer Audio, float[] Expected) Open(bool gpu, string clip)
    {
        string wav = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "audio", clip + ".wav");
        AudioModels.Require(AudioModels.Model(Model + "/classifier.ckpt"), wav, AudioModels.Reference(Reference));
        var model = AudioModels.Load(AudioModels.Open(gpu), AudioModels.Model(Model));
        var identifier = AudioModels.Client<ISpokenLanguageIdentifier>(model);
        var expected = JsonSerializer.Deserialize<Dictionary<string, float[]>>(File.ReadAllText(AudioModels.Reference(Reference)))![clip];
        return (model, identifier, WavFile.Read(wav), expected);
    }
}
