using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Speech;

/// <summary>
/// The <see cref="ISpeechRecognizer"/> of causal streaming audio language models (Voxtral Realtime, <see cref="AudioTowerParameters.Causal"/>). The
/// recording is padded as the model was trained (silence before it, to a whole number of steps and after it), the causal tower encodes it in one pass
/// into one embedding row per decoder step (80 ms), and the language model then runs one step per row: its input is the previous token's embedding plus
/// the row of the step. Most steps emit the pad token; a word is emitted a fixed number of steps (the delay) after it was spoken, preceded by the word
/// marker. The prompt is the start token and the pad token for the silent prefix and the delay. Recordings longer than the window are cut into
/// consecutive windows; <see cref="TranscribeStreamingAsync"/> yields one segment per window. A word starts with the word marker; its time is the step of its
/// marker less the delay (<see cref="WordTimings"/>). Live audio runs incrementally (<see cref="TranscribeLiveAsync"/>, CausalAudioSpeechRecognizer.Live.cs).
/// </summary>
internal sealed partial class CausalAudioSpeechRecognizer : ISpeechRecognizer
{
    private readonly TaskModel _model;
    private readonly IAudioFeatureExtractor _features;
    private readonly AudioPromptSettings _prompt;
    private readonly LlmModel _llm;
    private readonly ITokenizer _tokenizer;
    private readonly IServiceProvider? _services;
    private readonly int _maxFrames;
    private readonly int _framesPerToken;
    private readonly int _leftPad;
    private readonly int _delay;
    private readonly int _rightPad;
    private readonly int _positionAxes;
    private readonly int _wordMarker;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private CompiledModel? _encoder;
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the recognizer; nothing is compiled until the first request.</summary>
    /// <param name="model">A causal audio language model (<see cref="AudioLanguageModelDescription"/>).</param>
    /// <param name="services">The container a voice activity detector is resolved from, or <see langword="null"/>.</param>
    public CausalAudioSpeechRecognizer(TaskModel model, IServiceProvider? services = null)
    {
        _model = model;
        _services = services;
        _features = AudioFeatureExtractors.CreateRecognizerFrontEnd(model);
        var encoder = model.Description.Component(ModelComponentRoles.Encoder);
        _maxFrames = encoder.ConfigValue("maxFrames", 6000);
        _framesPerToken = encoder.ConfigValue("framesPerToken", 8);
        _leftPad = encoder.ConfigValue("leftPadTokens", 0);
        _delay = encoder.ConfigValue("delayTokens", 0);
        _rightPad = encoder.ConfigValue("rightPadTokens", 0);
        _prompt = AudioPromptSettings.FromComponent(model.Description.Component(ModelComponentRoles.Decoder));
        _llm = new LlmModel(model, leaveOpen: true);
        _tokenizer = _llm.Tokenizer;
        _positionAxes = model.Definition.Property(WellKnown.PositionAxes, 1);
        var marker = _tokenizer.Encode(WordMarkerToken, addSpecial: false, parseSpecial: true);
        _wordMarker = marker.Length == 1 ? marker[0] : -1;
        _fftSize = model.Description.Component(ModelComponentRoles.FeatureExtractor).ConfigValue("fftSize", 0);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public int SampleRate => _features.SampleRate;

    /// <summary>Whether <paramref name="model"/> is a causal audio language model this recognizer runs.</summary>
    /// <param name="model">A loaded speech-recognition model.</param>
    public static bool Handles(TaskModel model)
    {
        var description = model.Description;
        return description.TryGetComponent(ModelComponentRoles.Encoder, out var encoder)
            && encoder.ConfigValue("tower", "") == AudioTowerParameters.Causal
            && description.TryGetComponent(ModelComponentRoles.Decoder, out var decoder) && AudioPromptSettings.IsPresent(decoder)
            && description.TryGetComponent(ModelComponentRoles.FeatureExtractor, out _);
    }

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : serviceType.IsInstanceOfType(_llm) ? _llm : null;
    }

    /// <inheritdoc/>
    public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken).ConfigureAwait(false))
        {
            segments.Add(segment);
        }

        string text = string.Join(" ", segments.Select(s => s.Text.Trim()).Where(t => t.Length > 0));
        return new SpeechRecognitionResult(text, options?.Language, segments, audio.Duration);
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ObjectDisposedException.ThrowIf(_disposed, this);
        options = SpeechLanguages.ResolveFor(this, options ?? new SpeechRecognitionOptions());
        if (options.Translate)
        {
            throw new NotSupportedException("This model transcribes only; it does not translate.");
        }

        if (options.VoiceActivity is not null)
        {
            await foreach (var segment in VoiceActivityPresegmentation.TranscribeAsync(this, _services, audio, options, cancellationToken).ConfigureAwait(false))
            {
                yield return segment;
            }

            yield break;
        }

        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            _encoder ??= await Task.Run(() => _model.CompileComponent(ModelComponentRoles.Encoder, null, null, cancellationToken: cancellationToken), cancellationToken).ConfigureAwait(false);
            _session ??= await Task.Run(() => _llm.CreateSession(WellKnown.DecodeMultimodalGraph), cancellationToken).ConfigureAwait(false);
            using var mono = audio.ConvertTo(SampleRate, 1, _model.BufferPool);
            var samples = mono.Samples;
            int step = _framesPerToken * _features.HopLength;
            int padding = (_leftPad + _rightPad) * step;
            int window = (_maxFrames * _features.HopLength) - padding;
            window -= window % step;
            for (int start = 0; start < samples.Length || start == 0; start += window)
            {
                int first = start;
                int length = Math.Min(window, samples.Length - first);
                var segment = await Task.Run(() => RecognizeWindow(samples.Slice(first, length), first, options, cancellationToken), cancellationToken).ConfigureAwait(false);
                if (segment is not null)
                {
                    yield return segment;
                }

                if (samples.Length == 0)
                {
                    break;
                }
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The audio embedding rows of a padded recording ([rows, hidden] row-major, one per decoder step; compiles the encoder on first use).</summary>
    /// <param name="samples">The recording (unpadded).</param>
    /// <param name="cancellationToken">Cancels the lazy compilation of the encoder on the first call.</param>
    public float[] Encode(ReadOnlySpan<float> samples, CancellationToken cancellationToken = default)
    {
        var (embeddings, _) = EncodePooled(samples, cancellationToken);
        using (embeddings)
        {
            return embeddings.ToArray();
        }
    }

    // Encode's rows in a buffer rented from the model's pool (the caller owns it) and their count.
    private (PooledBuffer<float> Embeddings, int Rows) EncodePooled(ReadOnlySpan<float> samples, CancellationToken cancellationToken)
    {
        using var padded = Pad(samples);
        using var features = _features.Extract(padded.Span);
        return EncodeFeatures(features, cancellationToken);
    }

    /// <summary>The prompt: the start token, then the pad token for the silent prefix and the delay.</summary>
    public int[] PromptTokens()
    {
        var tokens = new List<int>(_tokenizer.Encode("<s>", addSpecial: false, parseSpecial: true));
        tokens.AddRange(Enumerable.Repeat(_prompt.AudioToken, _leftPad + _delay));
        return [.. tokens];
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _session?.Dispose();
        _encoder?.Dispose();
        _stem?.Dispose();
        _stream?.Dispose();
        (_features as IDisposable)?.Dispose();
        _gate.Dispose();
    }

    // The recording as the model saw it in training: silence for the prefix steps, the audio rounded up to whole steps, silence for the delay and a buffer.
    private PooledBuffer<float> Pad(ReadOnlySpan<float> samples)
    {
        int step = _framesPerToken * _features.HopLength;
        int audio = (samples.Length + step - 1) / step * step;
        var padded = _model.BufferPool.Rent<float>((_leftPad * step) + audio + (_rightPad * step));
        var span = padded.Span;
        span.Clear();
        samples.CopyTo(span[(_leftPad * step)..]);
        return padded;
    }

    private (PooledBuffer<float> Embeddings, int Rows) EncodeFeatures(AudioFeatures features, CancellationToken cancellationToken)
    {
        var encoder = _encoder ??= _model.CompileComponent(ModelComponentRoles.Encoder, null, null, cancellationToken: cancellationToken);
        int frames = features.Frames;
        var graph = encoder.Graph;
        Value Input(string name) => graph.Inputs.First(v => v.Input!.Name == name);
        int rows = frames / 2;
        int window = _model.Description.Component(ModelComponentRoles.Encoder).ConfigValue("slidingWindow", 0);
        using (var map = _model.BufferPool.Rent<float>(features.Values.Length))
        {
            features.WriteTimeMajor(map.Span);
            encoder.SetInput<float>(Input(ChunkedAudioTowerGraph.FeaturesInput), (ReadOnlySpan<float>)map.Span);
        }

        var positions = new int[rows];
        var spans = new int[rows * 2];
        for (int i = 0; i < rows; i++)
        {
            positions[i] = i;
            int from = window > 0 ? Math.Max(0, i - window + 1) : 0;
            spans[2 * i] = from;
            spans[(2 * i) + 1] = i + 1 - from;
        }

        encoder.SetInput<int>(Input(ChunkedAudioTowerGraph.PositionsInput), positions);
        encoder.SetInput<int>(Input(ChunkedAudioTowerGraph.SpansInput), spans);
        var run = new RunParameters();
        run.Symbols[WellKnown.AudioFrameSymbol] = frames;
        int outRows = frames / _framesPerToken;
        run.Symbols[WellKnown.EncoderSymbol] = outRows;
        encoder.Run(run);
        int width = (int)graph.Outputs[ChunkedAudioTowerGraph.EmbeddingsOutput].Shape[1].Fixed;
        var embeddings = _model.BufferPool.Rent<float>(outRows * width);
        encoder.GetOutput<float>(ChunkedAudioTowerGraph.EmbeddingsOutput, embeddings.Span);
        return (embeddings, outRows);
    }

    private TranscriptionSegment? RecognizeWindow(ReadOnlyMemory<float> samples, int firstSample, SpeechRecognitionOptions options, CancellationToken cancellationToken)
    {
        var (embeddings, rows) = EncodePooled(samples.Span, cancellationToken);
        using var decoder = new WindowDecoder(this, _session!, options.Sampling);
        decoder.AddRows(embeddings, rows);
        decoder.Advance(closed: true, cancellationToken);
        return Segment(decoder, firstSample, samples.Length, options);
    }

    // The segment of a decoded window (null when it has no text), with the words of its tokens.
    private TranscriptionSegment? Segment(WindowDecoder decoder, long firstSample, long length, SpeechRecognitionOptions options)
    {
        var generated = decoder.Generated;
        string text = _tokenizer.Decode([.. generated], skipSpecial: true).Trim();
        if (text.Length == 0)
        {
            return null;
        }

        var start = SampleTime(firstSample);
        return new TranscriptionSegment
        {
            Start = start,
            End = SampleTime(firstSample + length),
            Text = text,
            Words = WordTimings(generated, 0, generated.Count, start, closeLast: true).Words,
            Tokens = [.. generated],
            Language = options.Language,
            AverageLogProbability = generated.Count > 0 ? decoder.LogProbabilitySum / generated.Count : null,
        };
    }

    /// <summary>The name of the word-marker token, which starts every word of the output.</summary>
    public const string WordMarkerToken = "[STREAMING_WORD]";

    /// <summary>
    /// The words of a window's generated tokens from token <paramref name="from"/> on (the first must start a word): a word is the text after a word marker
    /// up to the next marker; it starts at the step of its marker and ends after the step of its last text token. Generated token k comes from the decoder
    /// step that saw audio step k + delay, so step k is the word's time (relative to the window's audio). A word is complete once the next marker came,
    /// or when <paramref name="closeLast"/> is set (the window ended).
    /// </summary>
    /// <param name="tokens">The window's generated tokens.</param>
    /// <param name="from">The first token to read (a word marker or the window's first token).</param>
    /// <param name="to">The tokens to read.</param>
    /// <param name="offset">The time of the window's first audio sample.</param>
    /// <param name="closeLast">Whether the last word is complete.</param>
    /// <returns>The complete words, the token after the last of them (where the next word starts) and the open word's text and start.</returns>
    internal (List<WordTiming> Words, int Next, string Open, TimeSpan OpenStart) WordTimings(IReadOnlyList<int> tokens, int from, int to, TimeSpan offset, bool closeLast)
    {
        double step = (double)_framesPerToken * _features.HopLength / SampleRate;
        TimeSpan At(int k) => offset + TimeSpan.FromSeconds(k * step);
        var words = new List<WordTiming>();
        var text = new List<int>();
        int start = from;
        int last = -1;
        void Close()
        {
            string word = _tokenizer.Decode([.. text], skipSpecial: true).Trim();
            if (word.Length > 0)
            {
                words.Add(new WordTiming(word, At(start), At(last + 1)));
            }

            text.Clear();
            last = -1;
        }

        for (int k = from; k < to; k++)
        {
            int id = tokens[k];
            if (id == _wordMarker)
            {
                if (k > start)
                {
                    Close();
                }

                start = k;
            }
            else if (id != _prompt.AudioToken)
            {
                text.Add(id);
                last = k;
            }
        }

        if (closeLast)
        {
            Close();
            return (words, to, "", At(to));
        }

        return (words, start, _tokenizer.Decode([.. text], skipSpecial: true).Trim(), At(start));
    }

    private TimeSpan SampleTime(long samples) => TimeSpan.FromTicks(samples * TimeSpan.TicksPerSecond / SampleRate);

    /// <summary>
    /// The decoder of one window: the prompt over the first rows, then one step per further audio row, the previous token in. The last row of a window
    /// is never fed (its token would come after the window), so a stream that is still open keeps the rows of its right padding to come.
    /// The rows arrive as pooled blocks (one per tower pass, #1547) that the decoder owns: a block goes back to its pool once every row of it was fed,
    /// the rest at <see cref="Dispose"/>.
    /// </summary>
    private sealed class WindowDecoder : IDisposable
    {
        private readonly List<(PooledBuffer<float> Block, int Rows)> _blocks = [];
        private int _blockBase;
        private int _width;
        private readonly CausalAudioSpeechRecognizer _owner;
        private readonly InferenceSession _session;
        private readonly Sampler _sampler;
        private readonly int[] _prompt;
        private float[]? _logits;
        private bool _prompted;

        public WindowDecoder(CausalAudioSpeechRecognizer owner, InferenceSession session, SamplingOptions sampling)
        {
            _owner = owner;
            _session = session;
            _prompt = owner.PromptTokens();
            session.Reset();
            _sampler = new Sampler(sampling);
            foreach (int t in _prompt)
            {
                _sampler.Accept(t);
            }
        }

        /// <summary>The audio embedding rows of the window so far.</summary>
        public int Rows { get; private set; }

        /// <summary>The generated tokens.</summary>
        public List<int> Generated { get; } = [];

        /// <summary>The summed log-probabilities of <see cref="Generated"/>.</summary>
        public double LogProbabilitySum { get; private set; }

        /// <summary>Whether the model ended the window (end of generation).</summary>
        public bool Ended { get; private set; }

        /// <summary>Takes ownership of a block of <paramref name="rows"/> audio embedding rows ([rows, width] row-major), the window's next ones.</summary>
        /// <param name="block">The rows; disposed by the decoder.</param>
        /// <param name="rows">Rows in the block.</param>
        public void AddRows(PooledBuffer<float> block, int rows)
        {
            if (rows == 0)
            {
                block.Dispose();
                return;
            }

            _width = block.Length / rows;
            _blocks.Add((block, rows));
            Rows += rows;
        }

        /// <summary>Returns the blocks still held to their pool.</summary>
        public void Dispose()
        {
            foreach (var (block, _) in _blocks)
            {
                block.Dispose();
            }

            _blockBase += _blocks.Sum(b => b.Rows);
            _blocks.Clear();
        }

        /// <summary>Runs every step the rows allow (all of them when <paramref name="closed"/>: the window's rows are all in).</summary>
        public void Advance(bool closed, CancellationToken cancellationToken)
        {
            int rows = Rows;
            int limit = (closed ? Math.Min(rows, _session.ContextLength) : _session.ContextLength) - _prompt.Length;
            // An open window's rows are all followed by its right padding; without padding the last received row may be the window's last.
            int feedable = closed || _owner._rightPad > 0 ? rows : rows - 1;
            if (!_prompted)
            {
                if (rows < _prompt.Length || (!closed && feedable < _prompt.Length))
                {
                    return;
                }

                using (var head = _owner._model.BufferPool.Rent<float>(_prompt.Length * _width))
                {
                    for (int i = 0; i < _prompt.Length; i++)
                    {
                        var (block, local) = Locate(i);
                        block.AsSpan(local * _width, _width).CopyTo(head.Span[(i * _width)..]);
                    }

                    _logits = _session.Process(_owner.Rows(_prompt, 0, _session.RopePosition), [Array(head)]);
                }

                _prompted = true;
                Release(_prompt.Length - 1);
            }

            while (!Ended)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_logits is not null)
                {
                    if (Generated.Count >= limit)
                    {
                        break;
                    }

                    int id = _sampler.Sample(_logits);
                    if (_owner._tokenizer.IsEndOfGeneration(id))
                    {
                        Ended = true;
                        break;
                    }

                    LogProbabilitySum += LogProbabilities.Of(_logits, id);
                    _sampler.Accept(id);
                    Generated.Add(id);
                    _logits = null;
                    continue;
                }

                int row = _prompt.Length + Generated.Count - 1;
                if (row >= feedable || Generated.Count >= limit)
                {
                    break;
                }

                var (array, at) = Locate(row);
                _logits = _session.Process(_owner.Rows([Generated[^1]], at, _session.RopePosition), [array]);
                Release(row + 1);
            }
        }

        // The rented array behind a pooled block (Process reads rows by index, so a longer rented array is fine).
        private static float[] Array(PooledBuffer<float> block)
            => MemoryMarshal.TryGetArray<float>(block.Memory, out var segment) && segment.Offset == 0 ? segment.Array! : block.ToArray();

        // The array of the block holding window row `row` and the row's index in it.
        private (float[] Array, int Row) Locate(int row)
        {
            int local = row - _blockBase;
            foreach (var (block, rows) in _blocks)
            {
                if (local < rows)
                {
                    return (Array(block), local);
                }

                local -= rows;
            }

            throw new ArgumentOutOfRangeException(nameof(row), row, $"Row {row} is not held (rows {_blockBase} to {Rows - 1}).");
        }

        // Returns the blocks whose rows all lie before `fed` (every later step reads later rows).
        private void Release(int fed)
        {
            while (_blocks.Count > 0 && _blockBase + _blocks[0].Rows <= fed)
            {
                _blocks[0].Block.Dispose();
                _blockBase += _blocks[0].Rows;
                _blocks.RemoveAt(0);
            }
        }
    }

    // The rows of consecutive steps as the multimodal graph's prompt: every row is a token whose embedding gets the step's audio row added.
    private MultimodalPrompt Rows(int[] tokens, int firstRow, int startPosition)
    {
        var index = new int[tokens.Length];
        var row = new int[tokens.Length];
        var positions = new int[tokens.Length * _positionAxes];
        for (int i = 0; i < tokens.Length; i++)
        {
            row[i] = firstRow + i;
            for (int a = 0; a < _positionAxes; a++)
            {
                positions[(i * _positionAxes) + a] = startPosition + i;
            }
        }

        return new MultimodalPrompt
        {
            Tokens = tokens,
            ImageIndex = index,
            ImageRow = row,
            Positions = positions,
            PositionAxes = _positionAxes,
            NextPosition = startPosition + tokens.Length,
        };
    }
}
