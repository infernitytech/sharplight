using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Native.Tests;

/// <summary>A speech synthesizer that "speaks" prepared pieces: whole (concatenated once, up front) or one by one.</summary>
internal sealed class FakeSpeechSynthesizer(IReadOnlyList<AudioBuffer> pieces, AudioBuffer whole) : ISpeechSynthesizer
{
    private readonly SpeechSynthesisResult _whole = new(whole, "fake");

    public int SampleRate => whole.SampleRate;

    public IReadOnlyList<string> Voices => ["fake"];

    public TaskClientMetadata Metadata { get; } = new("speech-synthesis", "fake", "fake");

    public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
        => Task.FromResult(_whole);

    public async IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        foreach (var piece in pieces)
        {
            await Task.CompletedTask;
            yield return piece;
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
