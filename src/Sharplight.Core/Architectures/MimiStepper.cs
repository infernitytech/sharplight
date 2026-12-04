using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Runs a streaming Mimi graph (<see cref="MimiGraph.EncodeStepGraph"/> or <see cref="MimiGraph.DecodeStepGraph"/>) of a model's codec component frame by frame: one frame of
/// audio to its codes, or one frame of codes to its audio, each run continuing the stream from the graph's states. <see cref="Reset"/> starts a new stream. A decoder
/// compiled for several frames per run (<see cref="FramesPerRun"/>, #1435) decodes up to that many frames per run, fewer padded (<see cref="MimiStream.FrameMaskInput"/>).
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
        FramesPerRun = encoder ? 1 : (int)MoshiStreams.Input(compiled, AudioCodecGraphs.CodesName(0)).Shape[0].Fixed;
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

    /// <summary>The frames a decoder run decodes at most (the graph's frames).</summary>
    public int FramesPerRun { get; }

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
    /// <param name="frames">The decoder's frames per run: above 1, the graph is rebuilt for them (<see cref="MoshiAdapter.MimiStepFramesDimension"/>).</param>
    public static MimiStepper? TryCreate(TaskModel model, string role, bool encoder, CancellationToken cancellationToken, int frames = 1)
    {
        string graph = encoder ? MimiGraph.EncodeStepGraph : MimiGraph.DecodeStepGraph;
        if (!model.Description.TryGetComponent(role, out var component) || !component.Graphs.Contains(graph))
        {
            return null;
        }

        var dimensions = !encoder && frames > 1 ? new Dictionary<string, long> { [MoshiAdapter.MimiStepFramesDimension] = frames } : null;
        return new MimiStepper(model.CompileComponent(role, graph, dimensions: dimensions, cancellationToken: cancellationToken), component, encoder);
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
        Run(1);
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
    public float[] Decode(ReadOnlySpan<int> codes, int card) => Decode(codes, codes.Length, 1, card);

    /// <summary>The audio of the stream's next <paramref name="frames"/> frames (up to <see cref="FramesPerRun"/>), decoded in one run.</summary>
    /// <param name="codes">The frames' codes of the first <paramref name="codebooks"/> codebooks, [frames, codebooks] (the other codebooks are masked out).</param>
    /// <param name="codebooks">The codebooks given per frame.</param>
    /// <param name="frames">The frames.</param>
    /// <param name="card">The codebook size (codes are clamped to it).</param>
    /// <returns>The frames' samples (<paramref name="frames"/> · <see cref="FrameSamples"/>).</returns>
    public float[] Decode(ReadOnlySpan<int> codes, int codebooks, int frames, int card)
    {
        if (_encoder)
        {
            throw new InvalidOperationException("Mimi: a streaming encoder does not decode.");
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(frames, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(frames, FramesPerRun);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(codebooks, Codebooks);
        if (codes.Length != frames * codebooks)
        {
            throw new ArgumentException($"Mimi: {codes.Length} codes for {frames} frames of {codebooks} codebooks.", nameof(codes));
        }

        var mask = new float[Codebooks];
        mask.AsSpan(0, codebooks).Fill(1f);
        _compiled.SetInput<float>(MoshiStreams.Input(_compiled, AudioCodecGraphs.MaskInput), mask);
        var column = new int[FramesPerRun];
        for (int q = 0; q < Codebooks; q++)
        {
            for (int f = 0; f < frames; f++)
            {
                column[f] = q < codebooks ? Math.Clamp(codes[(f * codebooks) + q], 0, card - 1) : 0;
            }

            _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.CodesName(q)), column);
        }

        Run(frames);
        var samples = new float[FramesPerRun * FrameSamples];
        _compiled.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
        return frames == FramesPerRun ? samples : samples[..(frames * FrameSamples)];
    }

    // One run of `valid` frames (the graph's first ones; the others are padding of a partial run).
    private void Run(int valid)
    {
        long past = _frames * _rowsPerFrame;
        int rows = FramesPerRun * _rowsPerFrame;
        var positions = new int[rows];
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = (int)(past + i);
        }

        _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.PositionsInput), positions);
        _compiled.SetInput<int>(MoshiStreams.Input(_compiled, AudioCodecGraphs.SpansInput), MimiGraph.StreamSpans(_windowRows, past, rows));
        if (FramesPerRun > 1)
        {
            SetPartialRun(valid);
        }

        var parameters = new RunParameters();
        parameters.Scalars[MimiStream.StateRowScalar] = 0;
        _compiled.Run(parameters);
        _frames += valid;
    }

    // The valid frames of a graph built for partial runs (MimiStream.FrameMaskInput, MimiStream.KeepRowsInput).
    private void SetPartialRun(int valid)
    {
        var frameMask = new float[FramesPerRun];
        frameMask.AsSpan(0, valid).Fill(1f);
        foreach (var input in _compiled.Graph.Inputs)
        {
            string name = input.Input!.Name;
            if (name == MimiStream.FrameMaskInput)
            {
                _compiled.SetInput<float>(input, frameMask);
            }
            else if (MimiStream.ParseKeepRowsInput(name) is var (rate, count))
            {
                var picked = new int[count];
                for (int j = 0; j < picked.Length; j++)
                {
                    picked[j] = (int)((valid * rate) + j);
                }

                _compiled.SetInput<int>(input, picked);
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose() => _compiled.Dispose();
}
