using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Tokenizers;

namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IAudioEmbedder"/> over the <see cref="AudioEmbedderGraphs"/> contract.</summary>
internal sealed class AudioEmbedderClient : IAudioEmbedder
{
    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly CompiledModel _audio;
    private readonly Graph.Value _featuresInput;
    private readonly CompiledModel? _text;
    private readonly Graph.Value? _tokens;
    private readonly Graph.Value? _positions;
    private readonly ITokenizer? _tokenizer;
    private readonly int _clipSamples;
    private readonly int _frames;
    private readonly int _views;
    private readonly int _positionOffset;
    private readonly int _maxTokens;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public AudioEmbedderClient(TaskModel model)
    {
        _model = model;
        var encoder = model.Description.Component(ModelComponentRoles.Encoder);
        SampleRate = encoder.ConfigValue(AudioEmbedderGraphs.SampleRateKey, 0);
        _clipSamples = encoder.ConfigValue(AudioEmbedderGraphs.ClipSamplesKey, 0);
        _frames = encoder.ConfigValue(AudioEmbedderGraphs.FramesKey, 0);
        _views = encoder.ConfigValue(AudioEmbedderGraphs.ViewsKey, 1);
        Dimensions = encoder.ConfigValue(AudioEmbedderGraphs.DimensionsKey, 0);
        _features = AudioFeatureExtractors.Create(model);
        _audio = model.CompileComponent(ModelComponentRoles.Encoder, AudioEmbedderGraphs.AudioGraph);
        _featuresInput = _audio.Graph.Inputs.First(v => v.Input!.Name == AudioEmbedderGraphs.FeaturesInput);
        if (model.Description.TryGetComponent(ModelComponentRoles.TextEncoder, out var text) && text.Graphs.Contains(AudioEmbedderGraphs.TextGraph))
        {
            _positionOffset = text.ConfigValue(AudioEmbedderGraphs.PositionOffsetKey, 0);
            _maxTokens = text.ConfigValue(AudioEmbedderGraphs.MaxTokensKey, 512);
            _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
            _text = model.CompileComponent(ModelComponentRoles.TextEncoder, AudioEmbedderGraphs.TextGraph);
            _tokens = _text.Graph.Inputs.First(v => v.Input!.Name == AudioEmbedderGraphs.TokensInput);
            _positions = _text.Graph.Inputs.First(v => v.Input!.Name == AudioEmbedderGraphs.PositionsInput);
        }

        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int Dimensions { get; }

    public int SampleRate { get; }

    public TimeSpan ClipDuration => TimeSpan.FromSeconds((double)_clipSamples / SampleRate);

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<AudioEmbeddingResult> EmbedAudioAsync(AudioBuffer audio, AudioEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new AudioEmbeddingOptions();
        return BackgroundCompute.RunAsync(_gate, () => Pooled(EmbedAudio(audio, options.LongAudio, options.Normalize, cancellationToken)), cancellationToken);
    }

    public Task<AudioEmbeddingResult> EmbedTextAsync(string text, AudioEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireText();
        bool normalize = options?.Normalize ?? true;
        return BackgroundCompute.RunAsync(_gate, () => Pooled(Normalized(EmbedText(text), normalize)), cancellationToken);
    }

    // The vector in a buffer of the model's pool, which the result owns.
    private AudioEmbeddingResult Pooled(float[] vector) => new(_model.BufferPool.RentCopy<float>(vector));

    public Task<AudioClassification> ClassifyZeroShotAsync(AudioBuffer audio, IReadOnlyList<string> candidates, AudioClassificationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(candidates);
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireText();
        options ??= new AudioClassificationOptions();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var embedding = Normalized(EmbedAudio(audio, options.LongAudio, cancellationToken, out float scale), true);
            var logits = new float[candidates.Count];
            for (int i = 0; i < logits.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var text = Normalized(EmbedText(candidates[i]), true);
                double dot = 0;
                for (int d = 0; d < text.Length; d++)
                {
                    dot += (double)embedding[d] * text[d];
                }

                logits[i] = (float)(dot * scale);
            }

            return Rank(logits, candidates, options.TopK);
        }, cancellationToken);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _audio.Dispose();
        _text?.Dispose();
        _gate.Dispose();
    }

    private static AudioClassification Rank(float[] logits, IReadOnlyList<string> labels, int topK)
    {
        var scores = VectorMath.Softmax(logits);

        int count = topK <= 0 ? logits.Length : Math.Min(topK, logits.Length);
        var best = Enumerable.Range(0, logits.Length).OrderByDescending(i => scores[i]).ThenBy(i => i).Take(count)
            .Select(i => new LabelScore(i, labels[i], scores[i], logits[i])).ToArray();
        return new AudioClassification(best);
    }

    private static float[] Normalized(float[] vector, bool normalize)
    {
        if (!normalize)
        {
            return vector;
        }

        double sum = 0;
        foreach (float v in vector)
        {
            sum += (double)v * v;
        }

        float inverse = (float)(1.0 / Math.Max(Math.Sqrt(sum), 1e-12));
        for (int i = 0; i < vector.Length; i++)
        {
            vector[i] *= inverse;
        }

        return vector;
    }

    private void RequireText()
    {
        if (_text is null)
        {
            throw new NotSupportedException("The model has no text tower.");
        }
    }

    private float[] EmbedAudio(AudioBuffer audio, LongAudioMode mode, bool normalize, CancellationToken cancellationToken)
        => Normalized(EmbedAudio(audio, mode, cancellationToken, out _), normalize);

    private float[] EmbedAudio(AudioBuffer audio, LongAudioMode mode, CancellationToken cancellationToken, out float scale)
    {
        using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
        var samples = mono.Samples;
        if (mode == LongAudioMode.Fusion && _views > 1 && samples.Length > _clipSamples)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var features = _features.Extract(samples.Span);
            return Run(FusionViews(features), out scale);
        }

        int clips = mode == LongAudioMode.Average ? Math.Max(1, (samples.Length + _clipSamples - 1) / _clipSamples) : 1;
        var sum = new float[Dimensions];
        scale = 1f;
        for (int c = 0; c < clips; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int from = c * _clipSamples;
            var clip = RepeatPad(samples.Span.Slice(from, Math.Min(_clipSamples, samples.Length - from)));
            var embedding = RunAudio(clip, out scale);
            for (int d = 0; d < sum.Length; d++)
            {
                sum[d] += embedding[d] / clips;
            }
        }

        return sum;
    }

    // The reference's "repeatpad": the clip is repeated as often as it fits, then padded with zeros.
    private float[] RepeatPad(ReadOnlySpan<float> samples)
    {
        var clip = new float[_clipSamples];
        if (samples.Length == 0)
        {
            return clip;
        }

        int repeats = Math.Max(1, _clipSamples / samples.Length);
        for (int r = 0; r < repeats && (r + 1) * samples.Length <= _clipSamples; r++)
        {
            samples.CopyTo(clip.AsSpan(r * samples.Length));
        }

        if (samples.Length > _clipSamples)
        {
            samples[.._clipSamples].CopyTo(clip);
        }

        return clip;
    }

    private float[] RunAudio(float[] clip, out float scale)
    {
        using var features = _features.Extract(clip);
        var view = new float[_frames * features.Channels];
        for (int t = 0; t < Math.Min(_frames, features.Frames); t++)
        {
            for (int ch = 0; ch < features.Channels; ch++)
            {
                view[(t * features.Channels) + ch] = features.Values[(ch * features.Frames) + t];
            }
        }

        if (_views == 1)
        {
            return Run(view, out scale);
        }

        // A clip no longer than the model's: the same mel in every view (transformers' feature extractor, fusion truncation).
        var input = new float[_views * view.Length];
        for (int v = 0; v < _views; v++)
        {
            view.CopyTo(input, v * view.Length);
        }

        return Run(input, out scale);
    }

    // The fusion views of a recording longer than a clip: [global, front, middle, back] x [frames, channels]. The global view is the whole mel resized to the
    // clip's frames (torch's bilinear interpolation without align_corners, along time only); the crops start at the middle start of each third of the possible
    // starts (numpy's array_split of 0 ... total - frames into three parts; transformers draws a random start from each part).
    internal static float[] FusionViews(AudioFeatures features, int frames, int views)
    {
        int total = features.Frames;
        int channels = features.Channels;
        var input = new float[views * frames * channels];
        float Mel(int t, int ch) => features.Values[(ch * total) + Math.Min(t, total - 1)];
        if (total <= frames)
        {
            for (int v = 0; v < views; v++)
            {
                for (int t = 0; t < Math.Min(total, frames); t++)
                {
                    for (int ch = 0; ch < channels; ch++)
                    {
                        input[(((v * frames) + t) * channels) + ch] = Mel(t, ch);
                    }
                }
            }

            return input;
        }

        double step = (double)total / frames;
        for (int t = 0; t < frames; t++)
        {
            double source = Math.Max(0.0, ((t + 0.5) * step) - 0.5);
            int low = Math.Min((int)source, total - 1);
            int high = Math.Min(low + 1, total - 1);
            double weight = source - low;
            for (int ch = 0; ch < channels; ch++)
            {
                input[(t * channels) + ch] = (float)(((1.0 - weight) * Mel(low, ch)) + (weight * Mel(high, ch)));
            }
        }

        var starts = CropStarts(total - frames + 1, views - 1);
        for (int c = 0; c < starts.Length; c++)
        {
            int offset = (c + 1) * frames * channels;
            for (int t = 0; t < frames; t++)
            {
                for (int ch = 0; ch < channels; ch++)
                {
                    input[offset + (t * channels) + ch] = Mel(starts[c] + t, ch);
                }
            }
        }

        return input;
    }

    // The middle start of each of numpy's array_split parts of 0 ... count - 1 (an empty part starts at 0, as in transformers).
    internal static int[] CropStarts(int count, int parts)
    {
        var starts = new int[parts];
        int offset = 0;
        for (int i = 0; i < parts; i++)
        {
            int length = (count / parts) + (i < count % parts ? 1 : 0);
            starts[i] = length == 0 ? 0 : offset + (length / 2);
            offset += length;
        }

        return starts;
    }

    private float[] FusionViews(AudioFeatures features) => FusionViews(features, _frames, _views);

    private float[] Run(float[] input, out float scale)
    {
        _audio.SetInput<float>(_featuresInput, input);
        _audio.Run(new RunParameters());
        var embedding = new float[Dimensions];
        _audio.GetOutput<float>(AudioEmbedderGraphs.EmbeddingOutput, embedding);
        var logitScale = new float[1];
        scale = 1f;
        if (_audio.Graph.Outputs.ContainsKey(AudioEmbedderGraphs.LogitScaleOutput))
        {
            _audio.GetOutput<float>(AudioEmbedderGraphs.LogitScaleOutput, logitScale);
            scale = logitScale[0];
        }

        return embedding;
    }

    private float[] EmbedText(string text)
    {
        var ids = _tokenizer!.Encode(text);
        if (ids.Length > _maxTokens)
        {
            int eos = _tokenizer.EosId ?? -1;
            ids = ids[.._maxTokens];
            if (eos >= 0 && _tokenizer.AddEos)
            {
                ids[^1] = eos;
            }
        }

        var positions = new int[ids.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = _positionOffset + i;
        }

        _text!.SetInput<int>(_tokens!, ids);
        _text.SetInput<int>(_positions!, positions);
        var parameters = new RunParameters();
        parameters.Symbols[WellKnown.TokenSymbol] = ids.Length;
        _text.Run(parameters);
        var embedding = new float[Dimensions];
        _text.GetOutput<float>(AudioEmbedderGraphs.EmbeddingOutput, embedding);
        return embedding;
    }
}
