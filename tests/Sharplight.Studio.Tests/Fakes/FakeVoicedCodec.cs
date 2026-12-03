using Sharplight.Audio;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A codec that decodes in voices and takes voices from recordings, like MiniCPM-o 4.5's token2wav (#1205): the codes are the input's samples scaled to [0, 1000), the
/// decoded audio is constant at the voice's index + 1 (so a test can tell the voice), and saved voices are recorded as added from the library (never loaded whole).
/// </summary>
internal sealed class FakeVoicedCodec : IAudioCodec, IVoicedAudioCodec, IVoiceCloner
{
    private readonly List<string> _added = [];

    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.AudioCodec, "fake-token2wav", "minicpmo_token2wav");

    public string VoiceArchitecture => "fake-token2wav";

    public int SampleRate => 8000;

    public int SamplesPerFrame => 80;

    public double FrameRate => 100;

    public int CodebookCount => 1;

    public int DefaultCodebooks => 1;

    public int CodebookSize => 1000;

    public string DefaultVoice => "default";

    public IReadOnlyList<string> BuiltInVoices { get; } = ["default", "female"];

    public IReadOnlyList<string> Voices
    {
        get
        {
            lock (_added)
            {
                return [.. BuiltInVoices, .. _added];
            }
        }
    }

    /// <summary>Whether the codec offers <see cref="IVoiceCloner"/> (imported with the encoders).</summary>
    public bool SupportsCloning { get; set; } = true;

    /// <summary>The voices added from a library (<see cref="AddVoice"/>), in order.</summary>
    public List<string> AddedFromLibrary { get; } = [];

    /// <summary>The voices the decodes used, in order.</summary>
    public List<string> Decoded { get; } = [];

    /// <summary>The voices taken from recordings.</summary>
    public List<(string Name, AudioBuffer Recording)> Cloned { get; } = [];

    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
    {
        var mono = audio.ConvertTo(SampleRate, 1).Samples.ToArray();
        var codes = mono.Select(sample => Math.Clamp((int)(Math.Abs(sample) * 999), 0, 999)).ToArray();
        return Task.FromResult(new CodecCodes(1, codes.Length, codes));
    }

    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default) => DecodeAsync(codes, DefaultVoice, cancellationToken);

    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, string voice, CancellationToken cancellationToken = default)
    {
        var voices = Voices;
        int index = voices.ToList().IndexOf(voice);
        if (index < 0)
        {
            throw new ArgumentException($"No voice '{voice}'.", nameof(voice));
        }

        lock (Decoded)
        {
            Decoded.Add(voice);
        }

        return Task.FromResult(new AudioBuffer(Enumerable.Repeat((index + 1) / 10f, codes.Frames).ToArray(), SampleRate));
    }

    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, string? referenceText = null, CancellationToken cancellationToken = default)
    {
        Cloned.Add((name, recording));
        lock (_added)
        {
            _added.Remove(name);
            _added.Add(name);
        }

        return Task.FromResult(new VoiceProfile
        {
            Name = name,
            Architecture = VoiceArchitecture,
            Tensors = new Dictionary<string, VoiceTensor> { ["cache"] = VoiceTensor.From([1f, 2f, 3f]) },
        });
    }

    public void AddVoice(VoiceLibrary library, string name)
    {
        if (library.ArchitectureOf(name) != VoiceArchitecture)
        {
            throw new ArgumentException($"'{name}' is no {VoiceArchitecture} voice.", nameof(name));
        }

        AddedFromLibrary.Add(name);
        lock (_added)
        {
            _added.Remove(name);
            _added.Add(name);
        }
    }

    public bool RemoveVoice(string name)
    {
        lock (_added)
        {
            return _added.Remove(name);
        }
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(this) && (serviceType != typeof(IVoiceCloner) || SupportsCloning) ? this : null;

    public void Dispose()
    {
    }
}
