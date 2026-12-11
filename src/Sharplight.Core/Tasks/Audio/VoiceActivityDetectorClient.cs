using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IVoiceActivityDetector"/> over the <see cref="VoiceActivityGraphs"/> contract.</summary>
internal sealed class VoiceActivityDetectorClient : IVoiceActivityDetector
{
    private readonly TaskModel _model;
    private readonly CompiledModel _compiled;
    private readonly Value _audio;
    private readonly Value _state;
    private readonly int _context;
    private readonly int _stateLength;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly RunParameters _parameters = new();
    private bool _disposed;

    public VoiceActivityDetectorClient(TaskModel model)
    {
        _model = model;
        var component = model.Description.Component(ModelComponentRoles.Encoder);
        SampleRate = component.Config[VoiceActivityGraphs.SampleRateKey].GetInt32();
        FrameSamples = component.Config[VoiceActivityGraphs.FrameSamplesKey].GetInt32();
        _context = component.Config[VoiceActivityGraphs.ContextSamplesKey].GetInt32();
        _compiled = model.CompileComponent(ModelComponentRoles.Encoder, VoiceActivityGraphs.StepGraph);
        _audio = _compiled.Graph.Inputs.First(v => v.Input!.Name == VoiceActivityGraphs.AudioInput);
        _state = _compiled.Graph.Inputs.First(v => v.Input!.Name == VoiceActivityGraphs.StateInput);
        _stateLength = (int)_state.Shape.Elements();
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public int SampleRate { get; }

    public int FrameSamples { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model);

    public IVoiceActivityStream CreateStream(int? sampleRate = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new VoiceActivityStream(this, sampleRate ?? SampleRate);
    }

    public Task<PooledBuffer<float>> GetProbabilitiesAsync(AudioBuffer audio, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var samples = mono.Samples.Span;
            var result = _model.BufferPool.Rent<float>((samples.Length + FrameSamples - 1) / FrameSamples);
            try
            {
                // The whole-buffer analysis is one stream over the audio, flushed at its end (#2873).
                var stream = new VoiceActivityStream(this, SampleRate);
                int written = stream.PushUnlocked(samples, result.Span, cancellationToken);
                stream.FlushUnlocked(result.Span[written..], cancellationToken);
                return result;
            }
            catch
            {
                result.Dispose();
                throw;
            }
        }, cancellationToken);
    }

    public async Task<IReadOnlyList<SpeechSegment>> DetectAsync(AudioBuffer audio, VoiceActivityDetectionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        using var probabilities = await GetProbabilitiesAsync(audio, cancellationToken).ConfigureAwait(false);
        long total = (long)Math.Round(audio.FrameCount * (double)SampleRate / audio.SampleRate);
        var segments = SpeechSegmentation.FromProbabilities(probabilities.Span, FrameSamples, SampleRate, total, options);
        if (audio.SampleRate == SampleRate)
        {
            return segments;
        }

        double scale = (double)audio.SampleRate / SampleRate;
        return [.. segments.Select(s => new SpeechSegment((long)Math.Round(s.StartSample * scale), Math.Min(audio.FrameCount, (long)Math.Round(s.EndSample * scale)), audio.SampleRate))];
    }

    public void Dispose()
        => ClientDisposal.Dispose(ref _disposed, _compiled, _gate);

    /// <summary>The model's buffer pool (the results of the streams).</summary>
    internal BufferPool BufferPool => _model.BufferPool;

    /// <summary>Serializes the frames of all streams of this detector (they share its compiled graph).</summary>
    internal SemaphoreSlim Gate => _gate;

    /// <summary>The context samples before each frame.</summary>
    internal int ContextSamples => _context;

    /// <summary>The length of the recurrent state.</summary>
    internal int StateLength => _stateLength;

    /// <summary>Whether the detector is disposed.</summary>
    internal bool IsDisposed => _disposed;

    /// <summary>Runs one frame; the caller holds <see cref="Gate"/>.</summary>
    /// <param name="window">The context samples, then the frame's samples.</param>
    /// <param name="state">The recurrent state; replaced by the new one.</param>
    /// <returns>The frame's speech probability.</returns>
    internal float RunFrame(float[] window, float[] state)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        Span<float> output = stackalloc float[1];
        _compiled.SetInput<float>(_audio, window);
        _compiled.SetInput<float>(_state, state);
        _compiled.Run(_parameters);
        _compiled.GetOutput<float>(VoiceActivityGraphs.ProbabilityOutput, output);
        _compiled.GetOutput<float>(VoiceActivityGraphs.StateOutput, state);
        return output[0];
    }
}
