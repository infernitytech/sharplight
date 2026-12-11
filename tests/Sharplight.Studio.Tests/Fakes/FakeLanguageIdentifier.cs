using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A spoken-language identifier that ranks scripted languages (restricted to the request's candidates) and records what it was asked.</summary>
internal sealed class FakeLanguageIdentifier : ISpokenLanguageIdentifier
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.SpokenLanguageIdentification, "fake-voxlingua107", "ecapa_language_id");

    public int SampleRate => 16000;

    /// <summary>The languages, most probable first, with their probabilities.</summary>
    public List<(string Language, float Probability)> Ranking { get; } = [("de", 0.7f), ("en", 0.12f), ("nl", 0.08f), ("fr", 0.05f), ("sv", 0.03f), ("da", 0.02f)];

    public IReadOnlyList<string> Languages => [.. Ranking.Select(entry => entry.Language)];

    public TimeSpan MaxDuration => TimeSpan.FromSeconds(30);

    /// <summary>The options of every request.</summary>
    public List<SpokenLanguageIdentificationOptions?> Requests { get; } = [];

    public Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        Requests.Add(options);
        var ranked = Ranking.Where(entry => options?.Candidates is not { } candidates || candidates.Contains(entry.Language))
            .Take(options?.TopK ?? 5)
            .Select((entry, index) => new LabelScore(index, entry.Language, entry.Probability, entry.Probability))
            .ToList();
        return Task.FromResult(new SpokenLanguageIdentification(ranked));
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
