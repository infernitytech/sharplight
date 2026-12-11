using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>A spoken-language identifier that names one language (the matching candidate when the request lists candidates) and counts its calls.</summary>
internal sealed class FakeLanguageIdentifier(string language) : ISpokenLanguageIdentifier
{
    private int _calls;

    public TaskClientMetadata Metadata { get; } = new("spoken-language-identification", "fake-voxlingua", "fake");

    public int SampleRate => 16000;

    public IReadOnlyList<string> Languages { get; } = ["en", "de", "fr"];

    public TimeSpan MaxDuration => TimeSpan.FromSeconds(30);

    /// <summary>The number of <see cref="IdentifyAsync"/> calls.</summary>
    public int Calls => Volatile.Read(ref _calls);

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        Interlocked.Increment(ref _calls);
        string label = options?.Candidates?.First(c => SpeechLanguages.Normalize(c) == language) ?? language;
        return Task.FromResult(new SpokenLanguageIdentification([new LabelScore(Languages.ToList().IndexOf(language), label, 1f, 0f)]));
    }

    public void Dispose()
    {
    }
}
