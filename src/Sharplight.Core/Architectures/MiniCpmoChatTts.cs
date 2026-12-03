using System.Numerics;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 2.6's speech decoder (<see cref="MiniCpmoChatTtsAdapter"/>), following <c>MiniCPMO._generate_mel_spec</c>, <c>ConditionalChatTTS.prefill_text</c> /
/// <c>generate</c> / <c>decode_to_mel_specs</c> and the Vocos of <c>initialize_vocos</c>: the spoken text through the ChatTTS tokenizer (<see cref="Prompt"/>),
/// the condition rows with the projected speaker row (<see cref="Condition"/>), four codes per step under the streaming text mask (<see cref="Codes"/>), the
/// DVAE's mel spectrogram (<see cref="Mel"/>) and Vocos' 24 kHz audio (<see cref="Vocode"/>). One request runs at a time.
/// </summary>
/// <remarks>
/// The reference keeps 300 reserved text slots in its KV cache (padding masked) and reveals the text to the audio ten tokens per 50 audio steps
/// (<c>make_streaming_chunk_mask_generation</c>). Here the cache holds only the condition's real rows, followed by the audio rows; the rotary positions are the
/// reference's (the audio start at slot <c>1 + speakers + 300</c>), and each step's key selection lists the text slots visible at its position and the audio
/// slots after the audio start (the start row itself is masked for every query, as in the reference). Feeding the whole text at once gives the same keys and
/// values as the reference's chunked prefill: text rows only ever attend earlier text rows.
/// </remarks>
internal sealed class MiniCpmoChatTts : ITaskClient
{
    private const int GenerateChunk = 25;   // _generate_mel_spec's output_chunk_size: generate runs 25 steps per call
    private const int MinNewTokens = 10;    // generate's min_new_token: the end code is masked for each call's first 10 steps
    private const int RepetitionWindow = 16;
    private const int MinTokensToKeep = 3;
    private const int Levels = 5;           // GFSQ levels (5, 5, 5, 5), two residual quantizers per group

    private readonly TaskModel _model;
    private readonly int _speakerToken;
    private readonly int _speakers;
    private readonly int _audioBos;
    private readonly int _reserved;
    private readonly int _textChunk;
    private readonly int _audioChunk;
    private readonly int _maxPositions;
    private readonly int _groups;
    private readonly int _fftSize;
    private readonly int _hop;
    private readonly Lazy<ITokenizer> _tokenizer;
    private readonly Lazy<Tables> _tables;
    private readonly Lock _gate = new();
    private CompiledModel? _step;
    private CompiledModel? _dvae;
    private CompiledModel? _vocoder;
    private bool _disposed;

    /// <summary>Creates the decoder; nothing is compiled until the first request.</summary>
    /// <param name="model">A loaded MiniCPM-o 2.6 TTS model.</param>
    public MiniCpmoChatTts(TaskModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        var text = model.Description.Component(MiniCpmoChatTtsAdapter.TextModelRole);
        Width = text.ConfigValue("hidden", 768);
        LlmHiddenSize = text.ConfigValue("llmHidden", 3584);
        Codebooks = text.ConfigValue("codebooks", 4);
        CodeCount = text.ConfigValue("codes", 626);
        _speakerToken = text.ConfigValue("speakerToken", 21143);
        _speakers = text.ConfigValue("speakerEmbeddings", 1);
        _audioBos = text.ConfigValue("audioBosToken", 21132);
        _reserved = text.ConfigValue("textReserved", 300);
        _textChunk = text.ConfigValue("textChunk", 10);
        _audioChunk = text.ConfigValue("audioChunk", 50);
        _maxPositions = text.ConfigValue("maxPositions", 4096);
        _groups = text.ConfigValue("dvaeGroups", 2);
        MelBins = text.ConfigValue("melBins", 100);
        DefaultSampling = new MiniCpmoChatTtsSampling
        {
            TopP = (float)text.ConfigValue("topP", 0.7), TopK = text.ConfigValue("topK", 20), RepetitionPenalty = (float)text.ConfigValue("repetitionPenalty", 1.0),
        };
        var vocoder = model.Description.Component(MiniCpmoChatTtsAdapter.VocoderRole);
        _fftSize = vocoder.ConfigValue("fftSize", 1024);
        _hop = vocoder.ConfigValue("hop", 256);
        SampleRate = model.Description.ConfigValue("sampleRate", 24000);
        _tokenizer = new Lazy<ITokenizer>(() => model.CreateTokenizer(ModelComponentRoles.Tokenizer));
        _tables = new Lazy<Tables>(() => new Tables(model.Definition, Width, LlmHiddenSize, Codebooks, _groups));
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>The release's sampling (<see cref="MiniCpmoChatTtsSampling"/>'s defaults with the model's top-p, top-k and repetition penalty).</summary>
    public MiniCpmoChatTtsSampling DefaultSampling { get; }

    /// <summary>The decoder's width (one condition row).</summary>
    public int Width { get; }

    /// <summary>The width of the LLM hidden state the projector takes.</summary>
    public int LlmHiddenSize { get; }

    /// <summary>The codebooks per step (4).</summary>
    public int Codebooks { get; }

    /// <summary>The codes per codebook including the end code (626; the end code is the last).</summary>
    public int CodeCount { get; }

    /// <summary>The end code.</summary>
    public int EndCode => CodeCount - 1;

    /// <summary>The mel bins (100).</summary>
    public int MelBins { get; }

    /// <summary>The output sample rate (24 kHz).</summary>
    public int SampleRate { get; }

    /// <summary>Whether <paramref name="model"/> is a MiniCPM-o 2.6 TTS model.</summary>
    /// <param name="model">A loaded model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(MiniCpmoChatTtsAdapter.TextModelRole, out var text) && text.ConfigValue("family", "") == MiniCpmoChatTtsAdapter.Architecture;

    /// <summary>
    /// The condition's ids as <c>prepare_tts_text</c> builds them, without the padding and the audio start: <c>[Stts]</c>, the speaker placeholders, the
    /// text's ChatTTS tokens (at most 300) and <c>[Etts]</c> (left out when the text fills the 300 slots).
    /// </summary>
    /// <param name="text">The spoken text.</param>
    public int[] Prompt(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var tokenizer = _tokenizer.Value;
        var tokens = tokenizer.Encode(text, addSpecial: false, parseSpecial: false);
        int count = Math.Min(tokens.Length, _reserved);
        int start = Special(tokenizer, "[Stts]");
        int end = Special(tokenizer, "[Etts]");
        var ids = new List<int>(count + _speakers + 2) { start };
        ids.AddRange(Enumerable.Repeat(_speakerToken, _speakers));
        ids.AddRange(tokens.AsSpan(0, count).ToArray());
        if (count < _reserved)
        {
            ids.Add(end);
        }

        return [.. ids];
    }

    // The id of one of the tokenizer's added tokens.
    private static int Special(ITokenizer tokenizer, string token)
        => tokenizer.Encode(token, addSpecial: false, parseSpecial: true) is [int id] ? id : throw new InvalidOperationException($"The ChatTTS tokenizer has no {token}.");

    /// <summary>
    /// The condition rows [ids, <see cref="Width"/>] (<c>merge_inputs_embeds</c>): the text embedding of every id, the speaker placeholders replaced by the
    /// speaker rows (the LLM hidden states through the projector — linear, ReLU, linear — L2-normalized).
    /// </summary>
    /// <param name="ids">The condition's ids (<see cref="Prompt"/>).</param>
    /// <param name="speaker">The LLM's final hidden states at the speaker tokens [speakers, <see cref="LlmHiddenSize"/>].</param>
    public float[] Condition(ReadOnlySpan<int> ids, ReadOnlySpan<float> speaker)
    {
        if (speaker.Length != _speakers * LlmHiddenSize)
        {
            throw new ArgumentException($"Expected {_speakers} speaker rows of width {LlmHiddenSize}, got {speaker.Length} values.", nameof(speaker));
        }

        var tables = _tables.Value;
        var rows = new float[ids.Length * Width];
        int next = 0;
        for (int i = 0; i < ids.Length; i++)
        {
            var row = rows.AsSpan(i * Width, Width);
            if (ids[i] == _speakerToken && next < _speakers)
            {
                var projected = tables.Project(speaker.Slice(next++ * LlmHiddenSize, LlmHiddenSize));
                float scale = 1f / MathF.Max(MathF.Sqrt(Dot(projected, projected)), 1e-12f);
                for (int j = 0; j < Width; j++)
                {
                    row[j] = projected[j] * scale;
                }
            }
            else
            {
                tables.TextEmbedding(ids[i], row);
            }
        }

        if (next != _speakers)
        {
            throw new ArgumentException($"The ids hold {next} speaker placeholders, the model takes {_speakers}.", nameof(ids));
        }

        return rows;
    }

    /// <summary>
    /// The codes of a condition [steps, <see cref="Codebooks"/>] (up to and excluding the step that chose the end code in any codebook, as <c>generate</c>
    /// returns them). Without an end code, generation stops after the first 25-step call that passes <paramref name="maxTokens"/> codes (as
    /// <c>_generate_mel_spec</c>'s <c>tts_max_new_tokens</c>), or at the end of the 4096 positions.
    /// </summary>
    /// <param name="ids">The condition's ids (<see cref="Prompt"/>).</param>
    /// <param name="speaker">The LLM's final hidden states at the speaker tokens.</param>
    /// <param name="sampling">The sampling (default <see cref="DefaultSampling"/>).</param>
    /// <param name="maxTokens">The reference's <c>tts_max_new_tokens</c> (2048).</param>
    /// <param name="cancellationToken">Stops generation between steps.</param>
    /// <param name="observe">Receives each step's raw logits [<see cref="Codebooks"/> · <see cref="CodeCount"/>], or <see langword="null"/>.</param>
    /// <param name="forced">Feeds these codes [steps · <see cref="Codebooks"/>] instead of the chosen ones (teacher forcing; generation ends after them), or <see langword="null"/>.</param>
    public int[] Codes(ReadOnlySpan<int> ids, ReadOnlySpan<float> speaker, MiniCpmoChatTtsSampling? sampling = null, int maxTokens = 2048,
        CancellationToken cancellationToken = default, Action<float[]>? observe = null, IReadOnlyList<int>? forced = null)
    {
        int n = ids.Length;
        if (n == 0 || n > 1 + _speakers + _reserved)
        {
            throw new ArgumentException($"The condition takes 1 to {1 + _speakers + _reserved} ids.", nameof(ids));
        }

        var condition = Condition(ids, speaker);
        sampling ??= DefaultSampling;
        var random = sampling.Seed is { } seed ? new Random(seed) : new Random();
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var tables = _tables.Value;
            var step = _step ??= _model.CompileComponent(MiniCpmoChatTtsAdapter.TextModelRole, MiniCpmoChatTtsGraphs.StepGraph);
            // The text rows: causal among themselves.
            var selection = new int[n * _maxPositions];
            selection.AsSpan().Fill(-1);
            for (int r = 0; r < n; r++)
            {
                for (int j = 0; j <= r; j++)
                {
                    selection[(r * _maxPositions) + j] = j;
                }
            }

            Run(step, condition, [.. Enumerable.Range(0, n)], selection, n, past: 0, logits: null);
            int bosPosition = 1 + _speakers + _reserved;
            int limit = Math.Min(_maxPositions - bosPosition, int.MaxValue);
            var codes = new List<int>();
            var logits = new float[Codebooks * CodeCount];
            var row = new float[Width];
            var keys = new int[_maxPositions];
            for (int s = 0; s < limit; s++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (forced is not null && s * Codebooks >= forced.Count)
                {
                    break;
                }

                if (forced is null && s > 0 && s % GenerateChunk == 0 && s > maxTokens)
                {
                    break;
                }

                if (s == 0)
                {
                    tables.TextEmbedding(_audioBos, row);
                }
                else
                {
                    Array.Clear(row);
                    for (int k = 0; k < Codebooks; k++)
                    {
                        tables.AddCodeEmbedding(k, codes[((s - 1) * Codebooks) + k], row);
                    }
                }

                // make_streaming_chunk_mask_generation at past_seen_tokens = the audio start position + s.
                int past = bosPosition + s;
                int visibleText = Math.Min((int)Math.Min(Math.Ceiling((past - _reserved) / (double)_audioChunk) * _textChunk, _reserved) + 1 + _speakers, n);
                keys.AsSpan().Fill(-1);
                for (int j = 0; j < visibleText; j++)
                {
                    keys[j] = j;
                }

                for (int j = 1; j <= s; j++)
                {
                    keys[visibleText + j - 1] = n + j;   // the audio rows after the start row; the start row (slot n) stays masked
                }

                Run(step, row, [past], keys, 1, past: n + s, logits);
                observe?.Invoke((float[])logits.Clone());
                bool finished = false;
                for (int k = 0; k < Codebooks; k++)
                {
                    int code = forced is not null ? forced[(s * Codebooks) + k] : Choose(logits.AsSpan(k * CodeCount, CodeCount), k, s, codes, sampling, random);
                    finished |= code == EndCode;
                    codes.Add(code);
                }

                if (finished)
                {
                    codes.RemoveRange(codes.Count - Codebooks, Codebooks);
                    break;
                }
            }

            return [.. codes];
        }
    }

    /// <summary>The mel spectrogram of codes (<c>decode_to_mel_specs</c>): [2 · steps, <see cref="MelBins"/>], time-major.</summary>
    /// <param name="codes">The codes [steps · <see cref="Codebooks"/>].</param>
    /// <param name="cancellationToken">Cancels the lazy compilation on the first call.</param>
    public float[] Mel(IReadOnlyList<int> codes, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(codes);
        int steps = codes.Count / Codebooks;
        if (steps == 0)
        {
            return [];
        }

        var features = _tables.Value.Features(codes, steps);
        int frames = steps * _groups;
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var dvae = _dvae ??= _model.CompileComponent(MiniCpmoChatTtsAdapter.DvaeRole, MiniCpmoChatTtsGraphs.DvaeGraph, cancellationToken: cancellationToken);
            dvae.SetInput<float>(MoshiStreams.Input(dvae, MiniCpmoChatTtsGraphs.FeaturesInput), features);
            var run = new RunParameters();
            run.Symbols[WellKnown.TokenSymbol] = frames;
            dvae.Run(run);
            var mel = new float[frames * MelBins];
            dvae.GetOutput<float>(MiniCpmoChatTtsGraphs.MelOutput, mel);
            return mel;
        }
    }

    /// <summary>Vocos over mel frames [frames, <see cref="MelBins"/>] (ISTFT head with 'same' padding): the 24 kHz waveform of frames · hop samples.</summary>
    /// <param name="mel">The mel frames.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation on the first call.</param>
    public float[] Vocode(float[] mel, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(mel);
        int frames = mel.Length / MelBins;
        if (frames == 0)
        {
            return [];
        }

        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var vocoder = _vocoder ??= _model.CompileComponent(MiniCpmoChatTtsAdapter.VocoderRole, VocosGraph.GraphName, cancellationToken: cancellationToken);
            vocoder.SetInput<float>(MoshiStreams.Input(vocoder, VocosGraph.MelInput), mel);
            var run = new RunParameters();
            run.Symbols[WellKnown.TokenSymbol] = frames;
            vocoder.Run(run);
            var spectrum = new float[frames * _fftSize];
            vocoder.GetOutput<float>(VocosGraph.FramesOutput, spectrum);
            return OverlapAdd.Synthesize(spectrum, frames, _fftSize, _hop, Window.Hann(_fftSize), (_fftSize - _hop) / 2);
        }
    }

    /// <summary>The speech of a text in the voice of a speaker row: <see cref="Prompt"/>, <see cref="Codes"/>, <see cref="Mel"/>, <see cref="Vocode"/>.</summary>
    /// <param name="text">The spoken text.</param>
    /// <param name="speaker">The LLM's final hidden states at the speaker tokens.</param>
    /// <param name="sampling">The sampling (default <see cref="DefaultSampling"/>).</param>
    /// <param name="cancellationToken">Stops generation between steps.</param>
    public float[] Speak(string text, ReadOnlySpan<float> speaker, MiniCpmoChatTtsSampling? sampling = null, CancellationToken cancellationToken = default)
        => Vocode(Mel(Codes(Prompt(text), speaker, sampling, cancellationToken: cancellationToken), cancellationToken), cancellationToken);

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _step?.Dispose();
            _dvae?.Dispose();
            _vocoder?.Dispose();
        }
    }

    private void Run(CompiledModel step, float[] rows, int[] positions, int[] selection, int count, int past, float[]? logits)
    {
        step.SetInput<float>(MoshiStreams.Input(step, MiniCpmoChatTtsGraphs.EmbeddingInput), rows);
        step.SetInput<int>(MoshiStreams.Input(step, MiniCpmoChatTtsGraphs.PositionsInput), positions);
        step.SetInput<int>(MoshiStreams.Input(step, MiniCpmoChatTtsGraphs.SelectionInput), selection);
        var run = new RunParameters();
        run.Symbols[WellKnown.TokenSymbol] = count;
        run.Scalars[WellKnown.PastScalar] = past;
        if (logits is null)
        {
            run.SkipOutputs.Add(MiniCpmoChatTtsGraphs.LogitsOutput);
            step.Run(run);
            return;
        }

        step.Run(run);
        var all = new float[count * logits.Length];
        step.GetOutput<float>(MiniCpmoChatTtsGraphs.LogitsOutput, all);
        all.AsSpan((count - 1) * logits.Length, logits.Length).CopyTo(logits);
    }

    // One codebook's code (ConditionalChatTTS.generate with gen_logits' processors).
    private int Choose(ReadOnlySpan<float> raw, int codebook, int step, List<int> codes, MiniCpmoChatTtsSampling sampling, Random random)
    {
        var scores = raw.ToArray();
        float temperature = sampling.Temperatures[codebook];
        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] /= temperature;
        }

        if (step > 0)
        {
            if (sampling.RepetitionPenalty != 1f)
            {
                // CustomRepetitionPenaltyLogitsProcessorRepeat: penalty^count over the codebook's last 16 codes.
                var counts = new Dictionary<int, int>();
                for (int s = Math.Max(0, step - RepetitionWindow); s < step; s++)
                {
                    int c = codes[(s * Codebooks) + codebook];
                    counts[c] = counts.GetValueOrDefault(c) + 1;
                }

                foreach (var (c, count) in counts)
                {
                    float alpha = MathF.Pow(sampling.RepetitionPenalty, count);
                    scores[c] = scores[c] < 0 ? scores[c] * alpha : scores[c] / alpha;
                }
            }

            TopP(scores, sampling.TopP);
            TopK(scores, sampling.TopK);
        }

        if (step % GenerateChunk < MinNewTokens)
        {
            scores[EndCode] = float.NegativeInfinity;
        }

        int best = 0;
        for (int i = 1; i < scores.Length; i++)
        {
            if (scores[i] > scores[best])
            {
                best = i;
            }
        }

        if (sampling.Greedy)
        {
            return best;
        }

        double total = 0;
        var weights = new double[scores.Length];
        for (int i = 0; i < scores.Length; i++)
        {
            weights[i] = float.IsNegativeInfinity(scores[i]) ? 0 : Math.Exp(scores[i] - scores[best]);
            total += weights[i];
        }

        double draw = random.NextDouble() * total;
        for (int i = 0; i < weights.Length; i++)
        {
            draw -= weights[i];
            if (draw < 0 && weights[i] > 0)
            {
                return i;
            }
        }

        return best;
    }

    // transformers' TopPLogitsWarper: the smallest set whose probability reaches top_p (at least 3 kept); the rest -inf.
    private static void TopP(float[] scores, float topP)
    {
        if (topP >= 1f)
        {
            return;
        }

        var order = Enumerable.Range(0, scores.Length).ToArray();
        Array.Sort(order, (x, y) => scores[x].CompareTo(scores[y]));   // ascending, as torch.sort
        float max = scores[order[^1]];
        double total = 0;
        foreach (float s in scores)
        {
            total += float.IsNegativeInfinity(s) ? 0 : Math.Exp(s - max);
        }

        double cumulative = 0;
        for (int i = 0; i < order.Length - MinTokensToKeep; i++)
        {
            float s = scores[order[i]];
            cumulative += float.IsNegativeInfinity(s) ? 0 : Math.Exp(s - max) / total;
            if (cumulative <= 1 - topP)
            {
                scores[order[i]] = float.NegativeInfinity;
            }
        }
    }

    // transformers' TopKLogitsWarper: scores below the k-th largest (k at least 3) become -inf.
    private static void TopK(float[] scores, int topK)
    {
        int k = Math.Min(Math.Max(topK, MinTokensToKeep), scores.Length);
        var sorted = (float[])scores.Clone();
        Array.Sort(sorted);
        float threshold = sorted[^k];
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] < threshold)
            {
                scores[i] = float.NegativeInfinity;
            }
        }
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var sum = Vector<float>.Zero;
        int i = 0;
        for (; i <= a.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            sum += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
        }

        float total = Vector.Sum(sum);
        for (; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }

        return total;
    }

    /// <summary>The host-side tables: the text embedding, the code embeddings, the speaker projector and the quantizer's output projections.</summary>
    private sealed class Tables
    {
        private readonly float[] _text;
        private readonly float[][] _code;
        private readonly float[] _w1;
        private readonly float[] _b1;
        private readonly float[] _w2;
        private readonly float[] _b2;
        private readonly float[][] _projectW;
        private readonly float[][] _projectB;
        private readonly int _width;
        private readonly int _llmWidth;
        private readonly int _codebooks;
        private readonly int _dims;

        public Tables(ModelDefinition definition, int width, int llmWidth, int codebooks, int groups)
        {
            var w = definition.Weights;
            string p = MiniCpmoChatTtsAdapter.Prefix;
            _width = width;
            _llmWidth = llmWidth;
            _codebooks = codebooks;
            _text = WeightConversions.ReadFloats(w[p + "emb_text.weight"]);
            _code = [.. Enumerable.Range(0, codebooks).Select(k => WeightConversions.ReadFloats(w[$"{p}emb_code.{k}.weight"]))];
            _w1 = WeightConversions.ReadFloats(w[p + "projector.linear1.weight"]);
            _b1 = WeightConversions.ReadFloats(w[p + "projector.linear1.bias"]);
            _w2 = WeightConversions.ReadFloats(w[p + "projector.linear2.weight"]);
            _b2 = WeightConversions.ReadFloats(w[p + "projector.linear2.bias"]);
            _projectW = [.. Enumerable.Range(0, groups).Select(g => WeightConversions.ReadFloats(w[$"{p}dvae.vq.{g}.project_out.weight"]))];
            _projectB = [.. Enumerable.Range(0, groups).Select(g => WeightConversions.ReadFloats(w[$"{p}dvae.vq.{g}.project_out.bias"]))];
            _dims = (int)w[$"{p}dvae.vq.0.project_out.weight"].Shape[1].Fixed;
            GroupWidth = _projectB[0].Length;
            if (codebooks % groups != 0)
            {
                throw new NotSupportedException($"MiniCPM-o TTS: {codebooks} codebooks do not split into {groups} quantizer groups.");
            }
        }

        public int GroupWidth { get; }

        public void TextEmbedding(int token, Span<float> target) => _text.AsSpan(token * _width, _width).CopyTo(target);

        public void AddCodeEmbedding(int codebook, int code, Span<float> target)
        {
            var row = _code[codebook].AsSpan(code * _width, _width);
            for (int i = 0; i < _width; i++)
            {
                target[i] += row[i];
            }
        }

        // projector: linear1 (LLM width → width), ReLU, linear2.
        public float[] Project(ReadOnlySpan<float> hidden)
        {
            var inner = Linear(_w1, _b1, hidden, _llmWidth);
            for (int i = 0; i < inner.Length; i++)
            {
                inner[i] = MathF.Max(inner[i], 0f);
            }

            return Linear(_w2, _b2, inner, _width);
        }

        // GFSQ._embed and DVAE.forward's interleave: per step and group g (codebooks 2g, 2g+1 are its two residual quantizers) the FSQ codes
        // (digit d of level 5 → d / 2 - 1, quantizer r scaled by 5^-r) summed and projected (project_out); group g's row is mel frame 2 · step + g.
        public float[] Features(IReadOnlyList<int> codes, int steps)
        {
            int groups = _projectW.Length;
            int residuals = _codebooks / groups;
            var features = new float[steps * groups * GroupWidth];
            var z = new float[_dims];
            for (int t = 0; t < steps; t++)
            {
                for (int g = 0; g < groups; g++)
                {
                    Array.Clear(z);
                    float scale = 1f;
                    for (int r = 0; r < residuals; r++)
                    {
                        int index = codes[(t * _codebooks) + (g * residuals) + r];
                        for (int d = 0; d < _dims; d++)
                        {
                            int digit = index % Levels;
                            index /= Levels;
                            z[d] += ((digit * 2f / (Levels - 1)) - 1f) * scale;
                        }

                        scale /= Levels;
                    }

                    var target = features.AsSpan(((t * groups) + g) * GroupWidth, GroupWidth);
                    var w = _projectW[g];
                    var b = _projectB[g];
                    for (int c = 0; c < GroupWidth; c++)
                    {
                        float sum = b[c];
                        for (int d = 0; d < _dims; d++)
                        {
                            sum += w[(c * _dims) + d] * z[d];
                        }

                        target[c] = sum;
                    }
                }
            }

            return features;
        }

        private static float[] Linear(float[] weight, float[] bias, ReadOnlySpan<float> x, int inputs)
        {
            int outputs = weight.Length / inputs;
            var y = new float[outputs];
            for (int o = 0; o < outputs; o++)
            {
                y[o] = Dot(weight.AsSpan(o * inputs, inputs), x) + bias[o];
            }

            return y;
        }
    }
}
