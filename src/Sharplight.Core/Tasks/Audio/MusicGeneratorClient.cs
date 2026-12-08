using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Audio;

/// <summary>The built-in <see cref="IMusicGenerator"/> over the <see cref="MusicGenerationGraphs"/> contract: codebook streams with a delay pattern, classifier-free guidance, codec decoding.</summary>
internal sealed class MusicGeneratorClient : IMusicGenerator, IMusicCodeGenerator
{
    private const int StreamChunkFrames = 50;
    private const int StreamContextFrames = 25;
    private const int StreamLookaheadFrames = 10;

    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly CompiledModel _text;
    private readonly CompiledModel _step;
    private readonly CompiledModel _unconditional;
    private readonly CompiledModel _codec;
    private readonly Graph.Value _tokens;
    private readonly Graph.Value? _condition;
    private readonly CompiledModel? _chroma;
    private readonly Graph.Value? _chromaInput;
    private readonly MelodyChroma? _melodyChroma;
    private readonly int _chromaRows;
    private readonly int _chromaBins;
    private readonly PrefixInputs? _stepPrefix;
    private readonly PrefixInputs? _unconditionalPrefix;
    private readonly Graph.Value[] _stepCodes;
    private readonly Graph.Value[] _unconditionalCodes;
    private readonly Graph.Value _stepPositions;
    private readonly Graph.Value _unconditionalPositions;
    private readonly Graph.Value _codecMask;
    private readonly Graph.Value[] _codecCodes;
    private readonly int _codebooks;
    private readonly int _channels;
    private readonly int _depth;
    private readonly int _vocabulary;
    private readonly int _maxSteps;
    private readonly int _maxTokens;
    private readonly int _conditionWidth;
    private readonly int _samplesPerFrame;
    private readonly int _codecFrames;
    private readonly int _codecCodebooks;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    public MusicGeneratorClient(TaskModel model)
    {
        _model = model;
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        var text = model.Description.Component(ModelComponentRoles.TextEncoder);
        var codec = model.Description.Component(ModelComponentRoles.Vocoder);
        _codebooks = decoder.ConfigValue(MusicGenerationGraphs.CodebooksKey, 0);
        _channels = decoder.ConfigValue(MusicGenerationGraphs.ChannelsKey, 1);
        _depth = _codebooks / _channels;
        _vocabulary = decoder.ConfigValue(MusicGenerationGraphs.VocabularyKey, 0);
        _maxSteps = decoder.ConfigValue(MusicGenerationGraphs.MaxStepsKey, 0);
        Defaults = new MusicGenerationDefaults((float)decoder.ConfigValue(MusicGenerationGraphs.GuidanceKey, 3.0), Temperature: 1f, TopK: 250, TopP: 1f);
        SampleRate = decoder.ConfigValue(MusicGenerationGraphs.SampleRateKey, 0);
        FrameRate = decoder.ConfigValue(MusicGenerationGraphs.FrameRateKey, 0.0);
        _maxTokens = text.ConfigValue(MusicGenerationGraphs.MaxTokensKey, 512);
        _conditionWidth = text.ConfigValue(MusicGenerationGraphs.ConditionWidthKey, 0);
        _samplesPerFrame = codec.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 0);
        _codecCodebooks = codec.ConfigValue(AudioCodecGraphs.CodebooksKey, 0);
        _codecFrames = (int)codec.SymbolBounds.GetValueOrDefault(WellKnown.TokenSymbol, 1500);
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        // The compiled graphs belong to this client: a constructor that throws (e.g. a decoder that does not fit the device) frees the ones
        // compiled so far, or their device memory stays held until the process exits.
        try
        {
            _text = model.CompileComponent(ModelComponentRoles.TextEncoder, MusicGenerationGraphs.TextGraph);
            _step = model.CompileComponent(ModelComponentRoles.Decoder, MusicGenerationGraphs.StepGraph);
            _unconditional = model.CompileComponent(ModelComponentRoles.Decoder, MusicGenerationGraphs.UnconditionalStepGraph);
            _codec = model.CompileComponent(ModelComponentRoles.Vocoder, AudioCodecGraphs.DecodeGraph);
            _tokens = _text.Graph.Inputs.First(v => v.Input!.Name == MusicGenerationGraphs.TokensInput);
            Prepended = decoder.ConfigValue(MusicGenerationGraphs.ConditioningKey, "") == MusicGenerationGraphs.PrependedConditioning;
            Capabilities = new MusicGenerationCapabilities { SupportsMelody = Prepended };
            if (Prepended)
            {
                _chromaBins = text.ConfigValue(MusicGenerationGraphs.ChromaBinsKey, 12);
                _chromaRows = text.ConfigValue(MusicGenerationGraphs.ChromaRowsKey, 235);
                _melodyChroma = new MelodyChroma(new MelodyChromaSettings(text.ConfigValue(MusicGenerationGraphs.ChromaSampleRateKey, 32000),
                    text.ConfigValue(MusicGenerationGraphs.ChromaFftSizeKey, 16384), text.ConfigValue(MusicGenerationGraphs.ChromaHopKey, 4096), _chromaBins,
                    text.ConfigValue(MusicGenerationGraphs.ChromaMaxSamplesKey, 960000)));
                _chroma = model.CompileComponent(ModelComponentRoles.TextEncoder, MusicGenerationGraphs.ChromaGraph);
                _chromaInput = _chroma.Graph.Inputs.First(v => v.Input!.Name == MusicGenerationGraphs.ChromaInput);
                _stepPrefix = new PrefixInputs(_step);
                _unconditionalPrefix = new PrefixInputs(_unconditional);
            }
            else
            {
                _condition = _step.Graph.Inputs.First(v => v.Input!.Name == MusicGenerationGraphs.ConditionInput);
            }

            _stepCodes = [.. Enumerable.Range(0, _codebooks).Select(q => _step.Graph.Inputs.First(v => v.Input!.Name == MusicGenerationGraphs.CodeInput(q)))];
            _unconditionalCodes = [.. Enumerable.Range(0, _codebooks).Select(q => _unconditional.Graph.Inputs.First(v => v.Input!.Name == MusicGenerationGraphs.CodeInput(q)))];
            _stepPositions = _step.Graph.Inputs.First(v => v.Input!.Name == "positions");
            _unconditionalPositions = _unconditional.Graph.Inputs.First(v => v.Input!.Name == "positions");
            _codecMask = _codec.Graph.Inputs.First(v => v.Input!.Name == AudioCodecGraphs.MaskInput);
            _codecCodes = [.. Enumerable.Range(0, _codecCodebooks).Select(q => _codec.Graph.Inputs.First(v => v.Input!.Name == AudioCodecGraphs.CodesName(q)))];
        }
        catch
        {
            DisposeGraphs();
            throw;
        }

        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public MusicGenerationDefaults Defaults { get; }

    public int SampleRate { get; }

    public double FrameRate { get; }

    /// <remarks>Melody models count the conditioning rows (chroma rows and a prompt of up to <see cref="MelodyPromptAllowance"/> tokens) against the positions.</remarks>
    public TimeSpan MaxDuration => TimeSpan.FromSeconds((_maxSteps - _depth - (Prepended ? _chromaRows + MelodyPromptAllowance : 0)) / FrameRate);

    public MusicGenerationCapabilities Capabilities { get; }

    /// <summary>The prompt tokens <see cref="MaxDuration"/> leaves room for on melody models; longer prompts shorten the longest music.</summary>
    private const int MelodyPromptAllowance = 64;

    /// <summary>True for melody models: the conditioning is prepended to the decoder's sequence (prefilled into the KV caches) instead of cross-attended.</summary>
    private bool Prepended { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<CodecCodes> GenerateCodesAsync(MusicGenerationRequest request, MusicGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new MusicGenerationOptions();
        long seed = AudioGenerationStreams.ResolveSeed(options.Seed);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var session = new Session(this, request, options, seed, cancellationToken);
            session.StepUntil(session.Frames);
            return session.Codes(0, session.Frames);
        }, cancellationToken);
    }

    public Task<AudioGenerationResult> GenerateAsync(MusicGenerationRequest request, MusicGenerationOptions? options = null, CancellationToken cancellationToken = default)
        => AudioGenerationStreams.CompleteAsync(Stream(request, options, pieces: false, cancellationToken));

    public IAsyncEnumerable<AudioGenerationUpdate> GenerateStreamingAsync(MusicGenerationRequest request, MusicGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
        => Stream(request, options, pieces: true, cancellationToken);

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        DisposeGraphs();
        _gate.Dispose();
    }

    /// <summary>Disposes the compiled graphs; also those of a constructor that threw, where the later ones are still null.</summary>
    private void DisposeGraphs()
    {
        _text?.Dispose();
        _chroma?.Dispose();
        _step?.Dispose();
        _unconditional?.Dispose();
        _codec?.Dispose();
    }

    /// <summary>
    /// Generates in chunks of <see cref="StreamChunkFrames"/> frames with an update after each; with <paramref name="pieces"/> every update carries the audio of
    /// its chunk (decoded with context and lookahead frames). The last update carries the whole audio, decoded at once.
    /// </summary>
    private IAsyncEnumerable<AudioGenerationUpdate> Stream(MusicGenerationRequest request, MusicGenerationOptions? options, bool pieces, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options ??= new MusicGenerationOptions();
        long seed = AudioGenerationStreams.ResolveSeed(options.Seed);
        return AudioGenerationStreams.Stream(_gate, (emit, token) =>
        {
            var session = new Session(this, request, options, seed, token);
            int emitted = 0;
            while (emitted < session.Frames)
            {
                int target = Math.Min(session.Frames, emitted + StreamChunkFrames + (pieces ? StreamLookaheadFrames : 0));
                session.StepUntil(target);
                int end = target == session.Frames || !pieces ? target : target - StreamLookaheadFrames;
                AudioBuffer? piece = null;
                if (pieces)
                {
                    int from = Math.Max(0, emitted - StreamContextFrames);
                    using var audio = Decode(session.Codes(from, target - from), token);
                    int skip = (emitted - from) * _samplesPerFrame * _channels;
                    int count = (end - emitted) * _samplesPerFrame * _channels;
                    piece = AudioBuffer.CopyOf(audio.Samples.Span.Slice(skip, count), SampleRate, _channels, _model.BufferPool);
                }

                emit(new AudioGenerationUpdate(end, session.Frames, Preview: piece));
                emitted = end;
            }

            emit(new AudioGenerationUpdate(session.Frames, session.Frames, new AudioGenerationResult(Decode(session.Codes(0, session.Frames), token), seed)));
        }, cancellationToken);
    }

    /// <summary>
    /// Decodes codes with the codec, one channel at a time: with stereo models the even codebooks are the left channel's, the odd ones the right channel's, and
    /// the channels are interleaved into the buffer.
    /// </summary>
    private AudioBuffer Decode(CodecCodes codes, CancellationToken cancellationToken)
    {
        var audioBuffer = AudioBuffer.RentSamples(_model.BufferPool, codes.Frames * _samplesPerFrame, _channels);
        try
        {
            Decode(codes, audioBuffer.Span, cancellationToken);
        }
        catch
        {
            audioBuffer.Dispose();
            throw;
        }

        return new AudioBuffer(audioBuffer, SampleRate, _channels);
    }

    private void Decode(CodecCodes codes, Span<float> audio, CancellationToken cancellationToken)
    {
        int perChannel = codes.Codebooks / _channels;
        var mask = new float[_codecCodebooks];
        mask.AsSpan(0, Math.Min(perChannel, _codecCodebooks)).Fill(1f);
        var part = new float[Math.Min(_codecFrames, codes.Frames) * _samplesPerFrame];
        for (int channel = 0; channel < _channels; channel++)
        {
            for (int start = 0; start < codes.Frames; start += _codecFrames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(_codecFrames, codes.Frames - start);
                _codec.SetInput<float>(_codecMask, mask);
                var zero = new int[count];
                for (int q = 0; q < _codecCodebooks; q++)
                {
                    _codec.SetInput<int>(_codecCodes[q], q < perChannel ? codes.Codebook((q * _channels) + channel).Slice(start, count).ToArray() : zero);
                }

                var parameters = new RunParameters();
                parameters.Symbols[WellKnown.TokenSymbol] = count;
                _codec.Run(parameters);
                var samples = part.AsSpan(0, count * _samplesPerFrame);
                _codec.GetOutput<float>(AudioCodecGraphs.AudioOutput, samples);
                int offset = start * _samplesPerFrame;
                for (int i = 0; i < samples.Length; i++)
                {
                    audio[((offset + i) * _channels) + channel] = samples[i];
                }
            }
        }
    }

    /// <summary>The inputs of a melody step graph.</summary>
    private sealed class PrefixInputs
    {
        public PrefixInputs(CompiledModel graph)
        {
            Graph.Value Find(string name) => graph.Graph.Inputs.First(v => v.Input!.Name == name);
            Prefix = Find(MusicGenerationGraphs.PrefixInput);
            CodeScale = Find(MusicGenerationGraphs.CodeScaleInput);
            LastRow = Find(MusicGenerationGraphs.LastRowInput);
            Positions = Find("positions");
            Codes = [.. graph.Graph.Inputs.Where(v => v.Input!.Name.StartsWith("code_", StringComparison.Ordinal) && v.Input.Name != MusicGenerationGraphs.CodeScaleInput)];
        }

        public Graph.Value Prefix { get; }

        public Graph.Value CodeScale { get; }

        public Graph.Value LastRow { get; }

        public Graph.Value Positions { get; }

        public Graph.Value[] Codes { get; }

        /// <summary>Sets the inputs of a one-row step: no prefix, code scale 1, its only row.</summary>
        public void SetStep(CompiledModel graph, int width)
        {
            graph.SetInput<float>(Prefix, new float[width]);
            graph.SetInput<float>(CodeScale, [1f]);
            graph.SetInput<int>(LastRow, [0]);
        }
    }

    /// <summary>The state of one generation: the delayed code streams and the step the decoders are at.</summary>
    private sealed class Session
    {
        private readonly MusicGeneratorClient _client;
        private readonly MusicGenerationRequest _request;
        private readonly bool _greedy;
        private readonly int _topK;
        private readonly float _topP;
        private readonly float _temperature;
        private readonly CancellationToken _cancellationToken;
        private readonly int[][] _delayed;
        private readonly Random _random;
        private readonly float _guidance;
        private readonly int _conditionRows;
        private float[] _condition = [];
        private float[] _unconditionalCondition = [];
        private readonly int _offset;
        private readonly float[] _guided;
        private readonly float[] _conditionalLogits;
        private readonly float[] _unconditionalLogits;
        private readonly int _length;
        private int _step;

        public Session(MusicGeneratorClient client, MusicGenerationRequest request, MusicGenerationOptions options, long seed, CancellationToken cancellationToken)
        {
            _client = client;
            _request = request;
            _cancellationToken = cancellationToken;
            int k = client._codebooks;
            if (request.Melody is not null && !client.Prepended)
            {
                throw new ArgumentException("This model takes no melody (MusicGenerationRequest.Melody); use a melody model such as MusicGen melody.", nameof(request));
            }

            Frames = (int)Math.Round(request.Duration.TotalSeconds * client.FrameRate);
            if (Frames < 1 || Frames + client._depth > client._maxSteps)
            {
                throw new ArgumentOutOfRangeException(nameof(request), $"The duration must be between one frame and {client.MaxDuration.TotalSeconds:0.##} s.");
            }

            _length = Frames + client._depth;
            _random = Seeds.CreateRandom(seed);
            _guidance = options.GuidanceScale ?? client.Defaults.GuidanceScale;
            _greedy = options.Greedy;
            _topK = options.TopK ?? client.Defaults.TopK;
            _topP = options.TopP ?? client.Defaults.TopP;
            _temperature = options.Temperature ?? client.Defaults.Temperature;
            _delayed = new int[k][];
            for (int q = 0; q < k; q++)
            {
                _delayed[q] = new int[_length];
                Array.Fill(_delayed[q], client._vocabulary);
            }

            _guided = new float[client._vocabulary];
            _conditionalLogits = new float[k * client._vocabulary];
            _unconditionalLogits = new float[k * client._vocabulary];
            _conditionRows = Encode();
            if (client.Prepended)
            {
                _offset = _conditionRows;
                if (_offset + _length > client._maxSteps)
                {
                    double longest = (client._maxSteps - client._depth - _offset) / client.FrameRate;
                    throw new ArgumentOutOfRangeException(nameof(request), $"With this prompt the duration must be between one frame and {longest:0.##} s.");
                }

                Prefill(client._step, client._stepPrefix!, _condition);
                if (_guidance != 1f)
                {
                    Prefill(client._unconditional, client._unconditionalPrefix!, _unconditionalCondition);
                }
            }
        }

        public int Frames { get; }

        /// <summary>Runs decoder steps until the first <paramref name="frames"/> frames of every codebook are complete.</summary>
        public void StepUntil(int frames)
        {
            int steps = Math.Min(_length - 1, frames + _client._depth - 1);
            while (_step < steps)
            {
                _cancellationToken.ThrowIfCancellationRequested();
                Step();
            }
        }

        /// <summary>The codes of <paramref name="count"/> frames from <paramref name="start"/> with the delay pattern removed.</summary>
        public CodecCodes Codes(int start, int count)
        {
            int k = _client._codebooks;
            var values = new int[k * count];
            for (int q = 0; q < k; q++)
            {
                _delayed[q].AsSpan(start + (q / _client._channels) + 1, count).CopyTo(values.AsSpan(q * count, count));
            }

            return new CodecCodes(k, count, values);
        }

        private int Encode()
        {
            var ids = _client._tokenizer.Encode(_request.Prompt);
            if (ids.Length > _client._maxTokens)
            {
                int eos = _client._tokenizer.EosId ?? -1;
                ids = ids[.._client._maxTokens];
                if (eos >= 0 && _client._tokenizer.AddEos)
                {
                    ids[^1] = eos;
                }
            }

            _client._text.SetInput<int>(_client._tokens, ids);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = ids.Length;
            _client._text.Run(parameters);
            var condition = new float[ids.Length * _client._conditionWidth];
            _client._text.GetOutput<float>(MusicGenerationGraphs.ConditionOutput, condition);
            if (!_client.Prepended)
            {
                _condition = condition;
                return ids.Length;
            }

            // Melody models: [chroma rows, text rows]; the unconditional branch gets chroma bin 0 in every row and zero text rows (transformers' null conditioning).
            int width = _client._conditionWidth;
            int bins = _client._chromaBins;
            float[] chroma;
            if (_request.Melody is { } melody)
            {
                using var mono = melody.ConvertTo(_client._melodyChroma!.Settings.SampleRate, 1, _client._model.BufferPool);
                chroma = _client._melodyChroma.OneHot(mono.Samples.Span);
            }
            else
            {
                chroma = new float[bins];
                chroma[0] = 1f;
            }

            var nullChroma = new float[chroma.Length];
            for (int i = 0; i < nullChroma.Length; i += bins)
            {
                nullChroma[i] = 1f;
            }

            int rows = _client._chromaRows + ids.Length;
            _condition = new float[rows * width];
            _unconditionalCondition = new float[rows * width];
            ChromaRows(chroma, _condition);
            ChromaRows(nullChroma, _unconditionalCondition);
            condition.CopyTo(_condition.AsSpan(_client._chromaRows * width));
            return rows;
        }

        /// <summary>Projects one-hot chroma rows and repeats (or cuts) them into the first chroma rows of <paramref name="destination"/>.</summary>
        private void ChromaRows(float[] chroma, float[] destination)
        {
            int width = _client._conditionWidth;
            int frames = chroma.Length / _client._chromaBins;
            _client._chroma!.SetInput<float>(_client._chromaInput!, chroma);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = frames;
            _client._chroma.Run(parameters);
            var projected = new float[frames * width];
            _client._chroma.GetOutput<float>(MusicGenerationGraphs.ConditionOutput, projected);
            for (int row = 0; row < _client._chromaRows; row++)
            {
                projected.AsSpan((row % frames) * width, width).CopyTo(destination.AsSpan(row * width, width));
            }
        }

        /// <summary>Runs the conditioning rows through a melody step graph (code scale 0), which fills its KV caches from position 0.</summary>
        private void Prefill(CompiledModel graph, PrefixInputs inputs, float[] condition)
        {
            int rows = condition.Length / _client._conditionWidth;
            var codes = new int[rows];
            var positions = new int[rows];
            for (int i = 0; i < rows; i++)
            {
                positions[i] = i;
            }

            foreach (var code in inputs.Codes)
            {
                graph.SetInput<int>(code, codes);
            }

            graph.SetInput<int>(inputs.Positions, positions);
            graph.SetInput<float>(inputs.CodeScale, new float[rows]);
            graph.SetInput<float>(inputs.Prefix, condition);
            graph.SetInput<int>(inputs.LastRow, [rows - 1]);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = rows;
            parameters.Scalars[WellKnown.PastScalar] = 0;
            _cancellationToken.ThrowIfCancellationRequested();
            graph.Run(parameters);
        }

        private void Step()
        {
            int k = _client._codebooks;
            int vocabulary = _client._vocabulary;
            int t = _step;
            int position = _offset + t;
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = 1;
            if (!_client.Prepended)
            {
                parameters.Symbols[WellKnown.EncoderSymbol] = _conditionRows;
            }

            parameters.Scalars[WellKnown.PastScalar] = position;
            for (int q = 0; q < k; q++)
            {
                _client._step.SetInput<int>(_client._stepCodes[q], [_delayed[q][t]]);
                _client._unconditional.SetInput<int>(_client._unconditionalCodes[q], [_delayed[q][t]]);
            }

            if (_client.Prepended)
            {
                _client._stepPrefix!.SetStep(_client._step, _client._conditionWidth);
                _client._unconditionalPrefix!.SetStep(_client._unconditional, _client._conditionWidth);
            }
            else
            {
                _client._step.SetInput<float>(_client._condition!, _condition);
            }

            _client._step.SetInput<int>(_client._stepPositions, [position]);
            _client._unconditional.SetInput<int>(_client._unconditionalPositions, [position]);
            var plain = new RunParameters();
            plain.Symbols[WellKnown.TokenSymbol] = 1;
            plain.Scalars[WellKnown.PastScalar] = position;
            _client._step.Run(parameters);
            _client._step.GetOutput<float>(MusicGenerationGraphs.LogitsOutput, _conditionalLogits);
            bool guide = _guidance != 1f;
            if (guide)
            {
                _client._unconditional.Run(plain);
                _client._unconditional.GetOutput<float>(MusicGenerationGraphs.LogitsOutput, _unconditionalLogits);
            }

            int next = t + 1;
            int depth = _client._depth;
            for (int q = 0; q < k; q++)
            {
                // The delay pattern: the first delay + 1 positions and the trailing positions are padding; the delay is the codebook's index within its
                // channel (stereo models alternate left and right codebooks).
                int delay = q / _client._channels;
                if (next <= delay || next >= _length - depth + 1 + delay)
                {
                    _delayed[q][next] = vocabulary;
                    continue;
                }

                for (int v = 0; v < vocabulary; v++)
                {
                    float c = _conditionalLogits[(q * vocabulary) + v];
                    _guided[v] = guide ? _unconditionalLogits[(q * vocabulary) + v] + (_guidance * (c - _unconditionalLogits[(q * vocabulary) + v])) : c;
                }

                _delayed[q][next] = _greedy ? Sampler.ArgMax(_guided) : Sample(_guided);
            }

            _step++;
        }

        private int Sample(float[] logits)
        {
            int n = logits.Length;
            var order = new int[n];
            for (int i = 0; i < n; i++)
            {
                order[i] = i;
            }

            Array.Sort(order, (a, b) => logits[b].CompareTo(logits[a]));
            int keep = _topK > 0 ? Math.Min(_topK, n) : n;
            float temperature = Math.Max(_temperature, 1e-4f);
            var probabilities = new double[keep];
            double max = logits[order[0]];
            double sum = 0;
            for (int i = 0; i < keep; i++)
            {
                probabilities[i] = Math.Exp((logits[order[i]] - max) / temperature);
                sum += probabilities[i];
            }

            double cumulative = 0;
            int count = keep;
            for (int i = 0; i < keep; i++)
            {
                cumulative += probabilities[i] / sum;
                if (_topP < 1f && cumulative >= _topP)
                {
                    count = i + 1;
                    break;
                }
            }

            double total = 0;
            for (int i = 0; i < count; i++)
            {
                total += probabilities[i];
            }

            double draw = _random.NextDouble() * total;
            for (int i = 0; i < count; i++)
            {
                draw -= probabilities[i];
                if (draw <= 0)
                {
                    return order[i];
                }
            }

            return order[count - 1];
        }
    }
}
