using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A speech synthesizer that returns a sine tone and records what it was asked.</summary>
internal sealed class FakeSynthesizer(string architecture = "outetts") : ISpeechSynthesizer, IVoiceCloner
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.SpeechSynthesis, "fake-tts", architecture);

    /// <summary>The language names the model takes (OmniVoice), empty for none.</summary>
    public IReadOnlyList<string> SupportedLanguages { get; set; } = [];

    /// <summary>The only guidance scales the model takes (a distilled Kyutai TTS), empty for any.</summary>
    public IReadOnlyList<float> GuidanceScales { get; set; } = [];

    /// <summary>Whether <see cref="GetService"/> offers the cloner (a Kyutai TTS model with voice embeddings implements it but offers none).</summary>
    public bool OffersCloner { get; set; } = true;

    public int SampleRate => 24000;

    public IReadOnlyList<string> Voices { get; set; } = [];

    /// <summary>Blocking work per step (a stand-in for a graph run that holds its thread), or zero.</summary>
    public TimeSpan StepWork { get; set; }

    /// <summary>
    /// Streamed chunks carry their origin instead of a tone: two samples, the 1-based request number and the 0-based word number, so a test can
    /// read the order of what was played.
    /// </summary>
    public bool LabelChunks { get; set; }

    /// <summary>Texts and options of every request.</summary>
    public List<(string Text, SpeechSynthesisOptions? Options, bool Streaming)> Requests { get; } = [];

    /// <summary>A tone of <paramref name="seconds"/>.</summary>
    public AudioBuffer Tone(double seconds) => new(Enumerable.Range(0, (int)(SampleRate * seconds)).Select(i => 0.3f * MathF.Sin(2 * MathF.PI * 440 * i / SampleRate)).ToArray(), SampleRate);

    public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
    {
        Requests.Add((text, options, false));
        return Task.FromResult(new SpeechSynthesisResult(Tone(1), options?.Voice?.ToString()));
    }

    public async IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        int request;
        lock (Requests)
        {
            Requests.Add((text, options, true));
            request = Requests.Count;
        }

        string[] words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < words.Length; i++)
        {
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            SlowWork.Block(StepWork);
            yield return LabelChunks ? new AudioBuffer(new float[] { request, i }, SampleRate) : Tone(0.2);
        }
    }

    public string VoiceArchitecture { get; set; } = "fake";

    /// <summary>The recordings voices were made from.</summary>
    public List<(string Name, AudioBuffer Recording, string? ReferenceText)> Cloned { get; } = [];

    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        Cloned.Add((name, recording, referenceText));
        return Task.FromResult(new VoiceProfile
        {
            Name = name,
            Architecture = VoiceArchitecture,
            ReferenceText = referenceText,
            Tensors = new Dictionary<string, VoiceTensor> { ["speaker"] = VoiceTensor.From([1f, 2f, 3f]) },
        });
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => serviceType == typeof(IVoiceCloner) && OffersCloner ? this : null;

    public void Dispose()
    {
    }
}
