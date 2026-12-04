using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>
/// The built-in <see cref="IAudioCodec"/> over the <see cref="AudioCodecGraphs"/> contract. Chunked codecs (<see cref="AudioCodecGraphs.ChunkLengthKey"/>) follow
/// transformers' <c>EncodecModel.encode</c> / <c>decode</c>: chunks start every stride samples until one reaches the end of the audio (the last one shorter,
/// zero-padded to whole frames; transformers would add a chunk lying wholly in the previous one's overlap, which its own stacking rejects when that chunk is short), each is encoded on its own (divided by its RMS scale when the codec normalizes), and the decoded chunks are overlap-added with triangular weights
/// (<c>_linear_overlap_add</c>).
/// </summary>
internal sealed class AudioCodecClient : IAudioCodec
{
    private readonly TaskModel _model;
    private readonly CompiledModel _encoder;
    private readonly CompiledModel _decoder;
    private readonly Value _audio;
    private readonly Value[] _decoderCodes;
    private readonly Value _mask;
    private readonly int _maxFrames;
    private readonly int _chunkLength;
    private readonly int _chunkStride;
    private readonly bool _normalize;
    private readonly Value? _encoderPositions;
    private readonly Value? _decoderPositions;
    private readonly Value? _encoderSpans;
    private readonly Value? _decoderSpans;
    private readonly (int Numerator, int Denominator) _encoderRows;
    private readonly (int Numerator, int Denominator) _decoderRows;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public AudioCodecClient(TaskModel model)
    {
        _model = model;
        var encoder = model.Description.Component(ModelComponentRoles.Encoder);
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        SampleRate = encoder.Config[AudioCodecGraphs.SampleRateKey].GetInt32();
        SamplesPerFrame = encoder.Config[AudioCodecGraphs.SamplesPerFrameKey].GetInt32();
        CodebookCount = encoder.Config[AudioCodecGraphs.CodebooksKey].GetInt32();
        DefaultCodebooks = encoder.Config[AudioCodecGraphs.DefaultCodebooksKey].GetInt32();
        CodebookSize = encoder.Config[AudioCodecGraphs.CodebookSizeKey].GetInt32();
        Channels = encoder.Config.TryGetValue(AudioCodecGraphs.ChannelsKey, out var channels) ? channels.GetInt32() : 1;
        _chunkLength = encoder.Config.TryGetValue(AudioCodecGraphs.ChunkLengthKey, out var chunk) ? chunk.GetInt32() : 0;
        _chunkStride = encoder.Config.TryGetValue(AudioCodecGraphs.ChunkStrideKey, out var stride) && stride.GetInt32() > 0 ? stride.GetInt32() : _chunkLength;
        _normalize = encoder.Config.TryGetValue(AudioCodecGraphs.NormalizeKey, out var normalize) && normalize.ValueKind == System.Text.Json.JsonValueKind.True;
        if (_chunkLength > 0 && _chunkLength % SamplesPerFrame != 0)
        {
            throw new InvalidOperationException($"The chunk length {_chunkLength} is not a whole number of {SamplesPerFrame}-sample frames.");
        }

        _maxFrames = (int)decoder.SymbolBounds.GetValueOrDefault(WellKnown.TokenSymbol, 1024);
        _encoder = model.CompileComponent(ModelComponentRoles.Encoder, AudioCodecGraphs.EncodeGraph);
        _decoder = model.CompileComponent(ModelComponentRoles.Decoder, AudioCodecGraphs.DecodeGraph);
        _audio = _encoder.Graph.Inputs.First(v => v.Input!.Name == AudioCodecGraphs.AudioInput);
        _mask = _decoder.Graph.Inputs.First(v => v.Input!.Name == AudioCodecGraphs.MaskInput);
        _decoderCodes = [.. Enumerable.Range(0, CodebookCount).Select(q => _decoder.Graph.Inputs.First(v => v.Input!.Name == AudioCodecGraphs.CodesName(q)))];
        _encoderPositions = _encoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == AudioCodecGraphs.PositionsInput);
        _decoderPositions = _decoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == AudioCodecGraphs.PositionsInput);
        _encoderSpans = _encoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == AudioCodecGraphs.SpansInput);
        _decoderSpans = _decoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == AudioCodecGraphs.SpansInput);
        _encoderRows = Rows(encoder);
        _decoderRows = Rows(decoder);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    private static (int, int) Rows(ModelComponent component)
        => (component.Config.TryGetValue(AudioCodecGraphs.PositionsNumeratorKey, out var n) ? n.GetInt32() : 1,
            component.Config.TryGetValue(AudioCodecGraphs.PositionsDenominatorKey, out var d) ? d.GetInt32() : 1);

    // The row positions and the single-sequence attention spans of a transformer inside the graph, when it has them.
    private static void SetPositions(CompiledModel compiled, Value? positions, Value? spans, (int Numerator, int Denominator) rows, int length)
    {
        int count = (int)((long)length * rows.Numerator / rows.Denominator);
        if (positions is not null)
        {
            var values = new int[count];
            for (int i = 0; i < count; i++)
            {
                values[i] = i;
            }

            compiled.SetInput<int>(positions, values);
        }

        if (spans is not null)
        {
            var values = new int[2 * count];
            for (int i = 0; i < count; i++)
            {
                values[(2 * i) + 1] = count;
            }

            compiled.SetInput<int>(spans, values);
        }
    }

    public int SampleRate { get; }

    public int Channels { get; }

    public int SamplesPerFrame { get; }

    public double FrameRate => (double)SampleRate / SamplesPerFrame;

    public int CodebookCount { get; }

    public int DefaultCodebooks { get; }

    public int CodebookSize { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<CodecCodes> EncodeAsync(AudioBuffer audio, AudioCodecOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        int codebooks = Math.Clamp(options?.Codebooks ?? DefaultCodebooks, 1, CodebookCount);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            using var input = Input(audio);
            return Encode(input.Samples.Span, codebooks, cancellationToken);
        }, cancellationToken);
    }

    public Task<AudioBuffer> DecodeAsync(CodecCodes codes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (codes.Codebooks < 1 || codes.Codebooks > CodebookCount)
        {
            throw new ArgumentException($"The codec has {CodebookCount} codebooks; the codes have {codes.Codebooks}.", nameof(codes));
        }

        int chunks = ChunkCount(codes.Frames);
        if (!codes.Scales.IsEmpty && codes.Scales.Length != chunks)
        {
            throw new ArgumentException($"{codes.Frames} frames are {chunks} chunks of this codec; the codes have {codes.Scales.Length} scales.", nameof(codes));
        }

        return BackgroundCompute.RunAsync(_gate, () => Decode(codes, cancellationToken), cancellationToken);
    }

    // The audio at the codec's rate and channel count, interleaved.
    private AudioBuffer Input(AudioBuffer audio)
    {
        if (Channels == 1 || audio.Channels == Channels)
        {
            return Channels == 1 ? audio.ConvertTo(SampleRate, 1, _model.BufferPool) : audio.Resample(SampleRate, _model.BufferPool);
        }

        using var monoBuffer = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
        var mono = monoBuffer.Samples.Span;
        var result = AudioBuffer.RentSamples(_model.BufferPool, mono.Length, Channels);
        try
        {
            for (int i = 0; i < mono.Length; i++)
            {
                result.Span.Slice(i * Channels, Channels).Fill(mono[i]);
            }
        }
        catch
        {
            result.Dispose();
            throw;
        }

        return new AudioBuffer(result, SampleRate, Channels);
    }

    private int ChunkFrames => _chunkLength / SamplesPerFrame;

    // The chunks of a chunked codec's code frames: all full but the last.
    private int ChunkCount(int frames) => _chunkLength > 0 ? Math.Max(1, (frames + ChunkFrames - 1) / ChunkFrames) : 1;

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _encoder.Dispose();
        _decoder.Dispose();
        _gate.Dispose();
    }

    private CodecCodes Encode(ReadOnlySpan<float> samples, int codebooks, CancellationToken cancellationToken)
    {
        int length = samples.Length / Channels;
        var pieces = new List<(int Start, int Length)>();
        if (_chunkLength > 0)
        {
            // Stop at the chunk that reaches the end: every chunk but the last is then whole, so the frame count alone gives the layout back.
            for (int offset = 0; offset < length; offset += _chunkStride)
            {
                pieces.Add((offset, Math.Min(_chunkLength, length - offset)));
                if (offset + _chunkLength >= length)
                {
                    break;
                }
            }
        }

        if (pieces.Count == 0)
        {
            pieces.Add((0, length));
        }

        int frames = pieces.Sum(c => (c.Length + SamplesPerFrame - 1) / SamplesPerFrame);
        var result = _model.BufferPool.Rent<int>(codebooks * frames);
        PooledBuffer<float>? scales = null;
        try
        {
            scales = _normalize ? _model.BufferPool.Rent<float>(pieces.Count) : null;
            int first = 0;
            for (int c = 0; c < pieces.Count; c++)
            {
                var piece = samples.Slice(pieces[c].Start * Channels, pieces[c].Length * Channels);
                if (scales is not null)
                {
                    float scale = Scale(piece);
                    scales.Span[c] = scale;
                    using var scaled = _model.BufferPool.Rent<float>(piece.Length);
                    for (int i = 0; i < piece.Length; i++)
                    {
                        scaled.Span[i] = piece[i] / scale;
                    }

                    first += EncodePiece(scaled.Span, codebooks, result.Span, frames, first, cancellationToken);
                }
                else
                {
                    first += EncodePiece(piece, codebooks, result.Span, frames, first, cancellationToken);
                }
            }
        }
        catch
        {
            result.Dispose();
            scales?.Dispose();
            throw;
        }

        return new CodecCodes(codebooks, frames, result, scales);
    }

    // transformers' scale of a chunk: the RMS of the channel mean, plus 1e-8 (in f32 as torch computes it).
    private float Scale(ReadOnlySpan<float> piece)
    {
        int length = piece.Length / Channels;
        double sum = 0;
        for (int t = 0; t < length; t++)
        {
            float mono = 0;
            for (int ch = 0; ch < Channels; ch++)
            {
                mono += piece[(t * Channels) + ch];
            }

            mono /= Channels;
            sum += (double)mono * mono;
        }

        return (float)Math.Sqrt(sum / Math.Max(length, 1)) + 1e-8f;
    }

    // Encodes one piece (a chunk, or the whole signal) in segments of at most the frame bound into the codes at frame first; returns its frame count.
    private int EncodePiece(ReadOnlySpan<float> samples, int codebooks, Span<int> result, int frames, int first, CancellationToken cancellationToken)
    {
        int length = samples.Length / Channels;
        int count = (length + SamplesPerFrame - 1) / SamplesPerFrame;
        for (int start = 0; start < count; start += _maxFrames)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int segmentFrames = Math.Min(_maxFrames, count - start);
            var segment = new float[segmentFrames * SamplesPerFrame * Channels];
            int from = start * SamplesPerFrame * Channels;
            samples.Slice(from, Math.Min(segment.Length, samples.Length - from)).CopyTo(segment);
            int rows = segmentFrames * SamplesPerFrame;
            _encoder.SetInput<float>(_audio, segment);
            SetPositions(_encoder, _encoderPositions, _encoderSpans, _encoderRows, rows);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = rows;
            _encoder.Run(parameters);
            var part = new int[segmentFrames];
            for (int q = 0; q < codebooks; q++)
            {
                _encoder.GetOutput<int>(AudioCodecGraphs.CodesName(q), part);
                part.CopyTo(result.Slice((q * frames) + first + start, segmentFrames));
            }
        }

        return count;
    }

    private AudioBuffer Decode(CodecCodes codes, CancellationToken cancellationToken)
    {
        if (_chunkLength <= 0)
        {
            var audio = AudioBuffer.RentSamples(_model.BufferPool, codes.Frames * SamplesPerFrame, Channels);
            try
            {
                DecodePiece(codes, 0, codes.Frames, audio.Span, cancellationToken);
                if (!codes.Scales.IsEmpty)
                {
                    Multiply(audio.Span, codes.Scales.Span[0]);
                }
            }
            catch
            {
                audio.Dispose();
                throw;
            }

            return new AudioBuffer(audio, SampleRate, Channels);
        }

        // transformers' _linear_overlap_add: triangular weights over the first chunk's length, normalized by their sum per sample.
        int chunks = ChunkCount(codes.Frames);
        int chunkFrames = ChunkFrames;
        int lastFrames = codes.Frames - ((chunks - 1) * chunkFrames);
        int firstLength = Math.Min(chunkFrames, codes.Frames) * SamplesPerFrame;

        // The end of the last chunk (transformers' total_size), or of an earlier one reaching past it.
        int total = 0;
        for (int c = 0; c < chunks; c++)
        {
            total = Math.Max(total, (c * _chunkStride) + ((c == chunks - 1 ? lastFrames : chunkFrames) * SamplesPerFrame));
        }
        var weight = new float[firstLength];
        for (int i = 0; i < weight.Length; i++)
        {
            float time = (float)(i + 1) / (firstLength + 1);
            weight[i] = 0.5f - Math.Abs(time - 0.5f);
        }

        var sumBuffer = AudioBuffer.RentSamples(_model.BufferPool, total, Channels);
        try
        {
            FillOverlapAdd(codes, sumBuffer.Span, total, chunks, chunkFrames, lastFrames, weight, cancellationToken);
        }
        catch
        {
            sumBuffer.Dispose();
            throw;
        }

        return new AudioBuffer(sumBuffer, SampleRate, Channels);
    }

    private void FillOverlapAdd(CodecCodes codes, Span<float> sum, int total, int chunks, int chunkFrames, int lastFrames, float[] weight, CancellationToken cancellationToken)
    {
        sum.Clear();
        var weights = new float[total];
        for (int c = 0; c < chunks; c++)
        {
            int frames = c == chunks - 1 ? lastFrames : chunkFrames;
            using var pieceBuffer = _model.BufferPool.Rent<float>(frames * SamplesPerFrame * Channels);
            var piece = pieceBuffer.Span;
            DecodePiece(codes, c * chunkFrames, frames, piece, cancellationToken);
            if (!codes.Scales.IsEmpty)
            {
                Multiply(piece, codes.Scales.Span[c]);
            }

            int offset = c * _chunkStride;
            int length = frames * SamplesPerFrame;
            for (int t = 0; t < length; t++)
            {
                float w = weight[t];
                weights[offset + t] += w;
                for (int ch = 0; ch < Channels; ch++)
                {
                    sum[((offset + t) * Channels) + ch] += w * piece[(t * Channels) + ch];
                }
            }
        }

        for (int t = 0; t < total; t++)
        {
            for (int ch = 0; ch < Channels; ch++)
            {
                sum[(t * Channels) + ch] /= weights[t];
            }
        }
    }

    private static void Multiply(Span<float> audio, float scale)
    {
        for (int i = 0; i < audio.Length; i++)
        {
            audio[i] *= scale;
        }
    }

    // Decodes frames [first, first + count) of the codes (interleaved samples), in segments of at most the frame bound.
    private void DecodePiece(CodecCodes codes, int first, int count, Span<float> audio, CancellationToken cancellationToken)
    {
        var mask = new float[CodebookCount];
        mask.AsSpan(0, codes.Codebooks).Fill(1f);
        for (int start = 0; start < count; start += _maxFrames)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int segmentFrames = Math.Min(_maxFrames, count - start);
            _decoder.SetInput<float>(_mask, mask);
            SetPositions(_decoder, _decoderPositions, _decoderSpans, _decoderRows, segmentFrames);
            var zero = new int[segmentFrames];
            for (int q = 0; q < CodebookCount; q++)
            {
                _decoder.SetInput<int>(_decoderCodes[q], q < codes.Codebooks ? codes.Codebook(q).Slice(first + start, segmentFrames).ToArray() : zero);
            }

            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = segmentFrames;
            _decoder.Run(parameters);
            var part = new float[segmentFrames * SamplesPerFrame * Channels];
            _decoder.GetOutput<float>(AudioCodecGraphs.AudioOutput, part);
            part.CopyTo(audio.Slice(start * SamplesPerFrame * Channels));
        }
    }
}
