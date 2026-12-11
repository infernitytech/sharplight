using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// The built-in <see cref="ISpokenLanguageIdentifier"/> over the <see cref="SpokenLanguageGraphs"/> contract: the front end on the host, one run of the graph
/// over the recording's features (up to the model's longest input), then a softmax over the model's languages or the request's candidates.
/// </summary>
internal sealed class SpokenLanguageIdentifierClient : ISpokenLanguageIdentifier
{
    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly CompiledModel _compiled;
    private readonly Value _input;
    private readonly int _maxFrames;
    private readonly int _minFrames;
    private readonly string[] _languages;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public SpokenLanguageIdentifierClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Components.First(c => c.Role == ModelComponentRoles.Encoder && c.Graphs.Contains(SpokenLanguageGraphs.Graph));
        _languages = component.Config.TryGetValue(SpokenLanguageGraphs.LabelsKey, out var labels) ? [.. labels.EnumerateArray().Select(l => l.GetString() ?? "")] : [];
        _features = AudioFeatureExtractors.Create(model);
        _maxFrames = component.ConfigValue(SpokenLanguageGraphs.MaxFramesKey, 0);
        _minFrames = component.ConfigValue(SpokenLanguageGraphs.MinFramesKey, 1);
        _compiled = model.CompileComponent(component.Role, SpokenLanguageGraphs.Graph);
        _input = _compiled.Graph.Inputs.First(v => v.Input!.Name == SpokenLanguageGraphs.FeaturesInput);
        long outputs = _compiled.Graph.Outputs[SpokenLanguageGraphs.LogitsOutput].Shape[-1].Fixed;
        if (_languages.Length != outputs || _maxFrames <= 0)
        {
            _compiled.Dispose();
            throw new InvalidDataException($"Spoken-language identifier: {_languages.Length} labels for {outputs} outputs, maxFrames {_maxFrames}.");
        }

        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int SampleRate => _features.SampleRate;

    public IReadOnlyList<string> Languages => _languages;

    public TimeSpan MaxDuration => TimeSpan.FromSeconds((double)(_maxFrames - 1) * _features.HopLength / _features.SampleRate);

    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, this, _model);

    public Task<SpokenLanguageIdentification> IdentifyAsync(AudioBuffer audio, SpokenLanguageIdentificationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new SpokenLanguageIdentificationOptions();
        ArgumentOutOfRangeException.ThrowIfNegative(options.TopK, nameof(options));
        var candidates = Candidates(options.Candidates);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var logits = Logits(mono.Samples.Span);
            return new SpokenLanguageIdentification(Rank(logits, candidates, options.TopK));
        }, cancellationToken);
    }

    public void Dispose()
        => ClientDisposal.Dispose(ref _disposed, _compiled, _gate);

    // The model's languages each candidate names (the first candidate of a language wins), with the candidate's own spelling; null for every language.
    private List<(int Index, string Label)>? Candidates(IReadOnlyCollection<string>? candidates)
    {
        if (candidates is null)
        {
            return null;
        }

        var matched = new List<(int Index, string Label)>();
        foreach (string candidate in candidates)
        {
            ArgumentNullException.ThrowIfNull(candidate, nameof(candidates));
            if (SpeechLanguages.TryMatch(candidate, _languages, out string? code))
            {
                int index = Array.IndexOf(_languages, code);
                if (!matched.Exists(m => m.Index == index))
                {
                    matched.Add((index, candidate));
                }
            }
        }

        return matched.Count > 0
            ? matched
            : throw new ArgumentException($"None of the candidate languages ({string.Join(", ", candidates)}) is one of the model's {_languages.Length} languages.", nameof(candidates));
    }

    // One run over the features of the recording's first MaxDuration, padded with silence to the model's shortest input.
    private float[] Logits(ReadOnlySpan<float> samples)
    {
        int maxSamples = (_maxFrames - 1) * _features.HopLength;
        int minSamples = (_minFrames - 1) * _features.HopLength;
        float[]? padded = null;
        if (samples.Length > maxSamples)
        {
            samples = samples[..maxSamples];
        }
        else if (samples.Length < minSamples)
        {
            padded = new float[minSamples];
            samples.CopyTo(padded);
            samples = padded;
        }

        using var features = _features.Extract(samples);
        _compiled.SetInput<float>(_input, features.ToTimeMajor());
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = features.Frames;
        _compiled.Run(run);
        var logits = new float[_languages.Length];
        _compiled.GetOutput<float>(SpokenLanguageGraphs.LogitsOutput, logits);
        return logits;
    }

    // The softmax over all languages or the candidates, best first, cut to topK (0: all).
    private List<LabelScore> Rank(float[] logits, List<(int Index, string Label)>? candidates, int topK)
    {
        var entries = candidates ?? [.. _languages.Select((code, i) => (i, code))];
        double peak = entries.Max(e => (double)logits[e.Index]);
        double total = entries.Sum(e => Math.Exp(logits[e.Index] - peak));
        var ranked = entries
            .Select(e => new LabelScore(e.Index, e.Label, (float)(Math.Exp(logits[e.Index] - peak) / total), logits[e.Index]))
            .OrderByDescending(s => s.Score)
            .ThenBy(s => s.Index);
        return [.. topK > 0 ? ranked.Take(topK) : ranked];
    }
}
