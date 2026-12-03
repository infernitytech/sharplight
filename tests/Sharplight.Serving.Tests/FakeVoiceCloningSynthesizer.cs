using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>A voice-cloning synthesizer: a voice is the recording's sample count; speaking remembers the voice it was given.</summary>
internal sealed class FakeVoiceCloningSynthesizer : ISpeechSynthesizer, IVoiceCloner
{
    public const string Family = "fake-cloning";

    public TaskClientMetadata Metadata { get; } = new("speech-synthesis", "fake-cloning-tts", "fake");

    public int SampleRate => 8000;

    public IReadOnlyList<string> Voices { get; } = ["builtin"];

    public string VoiceArchitecture => Family;

    public SpeechVoice? LastVoice { get; private set; }

    public object? GetService(Type serviceType, object? serviceKey = null) => serviceType.IsInstanceOfType(this) ? this : null;

    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        if (Voices.Contains(name))
        {
            throw new ArgumentException($"'{name}' is a built-in voice.", nameof(name));
        }

        return Task.FromResult(new VoiceProfile
        {
            Name = name,
            Architecture = Family,
            ReferenceText = referenceText,
            SampleRate = SampleRate,
            Tensors = new Dictionary<string, VoiceTensor> { ["samples"] = VoiceTensor.From(new[] { recording.Samples.Length }) },
        });
    }

    public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        LastVoice = options?.Voice;
        return Task.FromResult(new SpeechSynthesisResult(new AudioBuffer(new float[100], SampleRate), null));
    }

    public async IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        LastVoice = options?.Voice;
        await Task.Yield();
        yield return new AudioBuffer(new float[100], SampleRate);
    }

    public void Dispose()
    {
    }
}
