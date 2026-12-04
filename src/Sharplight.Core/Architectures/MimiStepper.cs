using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Runs a streaming Mimi graph (<see cref="MimiGraph.EncodeStepGraph"/> or <see cref="MimiGraph.DecodeStepGraph"/>) of a model's codec component frame by frame: one frame of
/// audio to its codes, or one frame of codes to its audio, each run continuing the stream from the graph's states. <see cref="Reset"/> starts a new stream.
/// </summary>
internal sealed class MimiStepper : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly int _rowsPerFrame;
    private readonly int _windowRows;
    private readonly bool _encoder;
    private long _frames;

    private MimiStepper(CompiledModel compiled, ModelComponent component, bool encoder)
    {
        _compiled = compiled;
        _encoder = encoder;
        FrameSamples = component.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        Codebooks = component.ConfigValue(AudioCodecGraphs.CodebooksKey, 32);
        _rowsPerFrame = encoder
            ? FrameSamples / component.ConfigValue(AudioCodecGraphs.PositionsDenominatorKey, 960)
            : component.ConfigValue(AudioCodecGraphs.PositionsNumeratorKey, 2);
        _windowRows = component.ConfigValue(MoshiAdapter.StreamWindowKey, 249);
    }

    /// <summary>The samples of one frame.</summary>
    public int FrameSamples { get; }

    /// <summary>The codec's codebooks.</summary>
    public int Codebooks { get; }

    /// <summary>The frames of the stream so far.</summary>
    public long Frames => _frames;

    /// <summary>
    /// Compiles the streaming encoder (<paramref name="encoder"/>) or decoder of <paramref name="model"/>'s codec component <paramref name="role"/>, or returns
    /// <see langword="null"/> when the component has no such graph (packages from before the streaming graphs).
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="role">The codec component's role.</param>
    /// <param name="encoder">The encoder (<see cref="MimiGraph.EncodeStepGraph"/>) or the decoder (<see cref="MimiGraph.DecodeStepGraph"/>).</param>
    /// <param name="cancellationToken">Stops the compilation.</param>
    public static MimiStepper? TryCreate(TaskModel model, string role, bool encoder, CancellationToken cancellationToken)
    {
        string graph = encoder ? MimiGraph.EncodeStepGraph : MimiGraph.DecodeStepGraph;
        if (!model.Description.TryGetComponent(role, out var component) || !component.Graphs.Contains(graph))
        {
            return null;
        }

        return new MimiStepper(model.CompileComponent(role, graph, cancellationToken: cancellationToken), component, encoder);
    }

    /// <summary>Starts a new stream: the states go back to zeros.</summary>
    public void Reset()
    {
        _compiled.ResetState();
        _frames = 0;
    }

    /// <summary>The codes of the stream's next frame.</summary>
    /// <param name="samples">The frame's samples (<see cref="FrameSamples"/>).</param>
    /// <param name="codebooks">The codebooks to return.</param>
    public int[] Encode(ReadOnlySpan<float> samples, int codebooks)
    {
        if (!_encoder)
        {
            throw new InvalidOperationException("Mimi: a streaming decoder does not encode.");
        }

        _compiled.SetInput<float>(MoshiStreams.Input(_compiled, AudioCodecGraphs.AudioInput), samples);
        _compiled.SetInput<float>(MoshiStreams.Input(_compiled, MimiStream.FreshInput), [_frames == 0 ? 1f : 0f]);
        Run();
        var codes = new int[codebooks];
        var code = new int[1];
        for (int q = 0; q < codebooks; q++)
        {
            _compiled.GetOutput<int>(AudioCodecGraphs.CodesName(q), code);
            codes[q] = code[0];
        }

        return codes;
    }

    /// <summary>The audio of the stream's next frame.</summary>
    /// <param name="codes">The frame's codes of the first codebooks (the others are masked out).</param>
    /// <param name="card">The codebook size (codes are clamped to it).</param>
    public float[] Decode(ReadOnlySpan<int> codes, int card)
    {
        if (_encoder)
        {
            throw new InvalidOperationException("Mimi: a streaming encoder does not decode.");
        }

        var mask = new float[Codebooks];
        mask.AsSpan(0, codes.Length).Fill(1f);
        _compiled.SetInput<float>(MoshiStreams.Input(_compiled, AudioCodecGraphs.MaskInput), mask);
        for (int q = 0; q < Codebooks; q++)
        {
            _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.CodesName(q)), [q < codes.Length ? Math.Clamp(codes[q], 0, card - 1) : 0]);
        }

        Run();
        var samples = new float[FrameSamples];
        _compiled.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
        return samples;
    }

    private void Run()
    {
        long past = _frames * _rowsPerFrame;
        var positions = new int[_rowsPerFrame];
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = (int)(past + i);
        }

        _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.PositionsInput), positions);
        _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.SpansInput), MimiGraph.StreamSpans(_windowRows, past, _rowsPerFrame));
        var parameters = new RunParameters();
        parameters.Scalars[MimiStream.StateRowScalar] = 0;
        _compiled.Run(parameters);
        _frames++;
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
