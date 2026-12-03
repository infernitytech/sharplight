using System.Text.Json;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// An audio-text embedder (CLAP) that scores candidates by their place in the list and records the options of every tagging request; its model
/// description (served through <see cref="GetService"/>) gives the audio encoder <see cref="Views"/> mel views (4 = a fusion model).
/// </summary>
internal sealed class FakeAudioEmbedder : IAudioEmbedder
{
    public TaskClientMetadata Metadata { get; } = new(ModelKinds.AudioEmbedding, "fake-clap", "clap");

    /// <summary>The encoder's <see cref="AudioEmbedderGraphs.ViewsKey"/>, or null for a description without it.</summary>
    public int? Views { get; set; }

    /// <summary>The options of every tagging request.</summary>
    public List<AudioClassificationOptions?> Requests { get; } = [];

    public int Dimensions => 4;

    public int SampleRate => 48000;

    public TimeSpan ClipDuration => TimeSpan.FromSeconds(10);

    public Task<AudioEmbeddingResult> EmbedAudioAsync(AudioBuffer audio, AudioEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => Task.FromResult(new AudioEmbeddingResult(new float[Dimensions]));

    public Task<AudioEmbeddingResult> EmbedTextAsync(string text, AudioEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
        => Task.FromResult(new AudioEmbeddingResult(new float[Dimensions]));

    public Task<AudioClassification> ClassifyZeroShotAsync(AudioBuffer audio, IReadOnlyList<string> candidates, AudioClassificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        Requests.Add(options);
        return Task.FromResult(new AudioClassification([.. candidates.Select((label, index) => new AudioLabelScore(index, label, 1f / (index + 1), 0f))]));
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        if (serviceType != typeof(ModelDescription))
        {
            return null;
        }

        var config = new Dictionary<string, JsonElement>();
        if (Views is { } views)
        {
            config[AudioEmbedderGraphs.ViewsKey] = JsonSerializer.SerializeToElement(views);
        }

        return new ModelDescription
        {
            Kind = ModelKinds.AudioEmbedding,
            Components = [new ModelComponent { Role = ModelComponentRoles.Encoder, Graphs = [AudioEmbedderGraphs.AudioGraph], Config = config }],
        };
    }

    public void Dispose()
    {
    }
}
