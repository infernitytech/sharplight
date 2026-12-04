using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A synthesizer that answers every request with the same <see cref="AudioBuffer"/> (no allocation of its own), so allocation checks of the speech
/// endpoints (#1517, <see cref="ServerBufferTests"/>) measure only the serving layer.
/// </summary>
internal sealed class FixedSpeechSynthesizer(AudioBuffer audio) : ISpeechSynthesizer
{
    private readonly Task<SpeechSynthesisResult> _result = Task.FromResult(new SpeechSynthesisResult(audio, null));

    public TaskClientMetadata Metadata { get; } = new("speech-synthesis", "fixed-tts", "fake");

    public int SampleRate => audio.SampleRate;

    public IReadOnlyList<string> Voices { get; } = ["alloy"];

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default) => _result;

    public async IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await Task.Yield();
        yield return audio;
    }

    public void Dispose()
    {
    }
}
