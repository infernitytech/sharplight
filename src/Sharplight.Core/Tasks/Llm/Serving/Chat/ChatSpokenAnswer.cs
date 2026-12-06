using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// One answer spoken in the chat model's own voice (<see cref="IChatSpeechOutput.BeginAnswerAsync"/>, #1058). Set it as <see cref="ChatRequest.Speech"/>: the
/// prompt then asks for a spoken answer (MiniCPM-o's TTS template) and the engine keeps the answer tokens' hidden states; when the text is complete the model speaks
/// it and <see cref="ReadAudioAsync"/> yields the audio in chunks as they are decoded. A failed or cancelled generation ends the audio without any. A voice that
/// streams (#1158, MiniCPM-o's streaming mode) starts speaking with the answer's first text chunk, while the text is still generated; a failed or cancelled
/// generation then ends the audio after what was already spoken. A streaming voice that reads the prompt's rows too (#1194, Qwen2.5-Omni's talker) gets them
/// through the same stream, ahead of the answer's.
/// </summary>
public sealed class ChatSpokenAnswer : IHiddenStateSink, IDisposable
{
    private readonly Func<ChatAnswerRows, CancellationToken, IAsyncEnumerable<AudioBuffer>>? _speak;
    private readonly Func<ChatAnswerStream, CancellationToken, IAsyncEnumerable<AudioBuffer>>? _speakStreaming;
    private readonly ChatAnswerStream? _stream;
    private int _speaking;
    /// <summary>Set once the first audio chunk is out.</summary>
    private int _firstAudio;
    // Not SingleReader: Dispose drains (and disposes) the chunks nobody read, possibly while a reader stops.
    private readonly Channel<AudioBuffer> _audio = Channel.CreateUnbounded<AudioBuffer>(new UnboundedChannelOptions { SingleReader = false, SingleWriter = true });
    private readonly CancellationTokenSource _stop = new();
    private int[] _tokens = new int[64];
    private float[] _hidden = [];
    private int _width;
    private int _count;
    private int _completed;
    private ChatAnswerPrompt _prompt = ChatAnswerPrompt.None;

    /// <summary>Creates an answer.</summary>
    /// <param name="voice">The voice it is spoken with.</param>
    /// <param name="sampleRate">The audio's sample rate.</param>
    /// <param name="templateContext">Chat-template variables of a prompt for a spoken answer (MiniCPM-o: <c>use_tts_template</c>).</param>
    /// <param name="stopTokens">Tokens that end a spoken answer (MiniCPM-o: <c>&lt;|tts_eos|&gt;</c>), where the vocabulary has them.</param>
    /// <param name="speak">Speaks the answer: its fed tokens and their hidden states (<see cref="ChatAnswerRows"/>) → audio chunks.</param>
    /// <param name="includesPrompt">Whether <paramref name="speak"/> needs the prompt's rows too (Qwen2.5-Omni's talker, #1029); the prompt is then computed
    /// in full (no prefix-cache reuse).</param>
    /// <param name="systemPrompt">The system prompt a spoken answer needs when the conversation has none (Qwen2.5-Omni's), or <see langword="null"/>.</param>
    internal ChatSpokenAnswer(string voice, int sampleRate, IReadOnlyDictionary<string, object?> templateContext, IReadOnlyList<string> stopTokens,
        Func<ChatAnswerRows, CancellationToken, IAsyncEnumerable<AudioBuffer>> speak, bool includesPrompt = false, string? systemPrompt = null)
    {
        ArgumentNullException.ThrowIfNull(speak);
        Voice = voice;
        SampleRate = sampleRate;
        TemplateContext = templateContext;
        StopTokens = stopTokens;
        _speak = speak;
        IncludesPrompt = includesPrompt;
        SystemPrompt = systemPrompt;
    }

    /// <summary>Creates an answer spoken while its text is generated (#1158).</summary>
    /// <param name="voice">The voice it is spoken with.</param>
    /// <param name="sampleRate">The audio's sample rate.</param>
    /// <param name="templateContext">Chat-template variables of a prompt for a spoken answer (MiniCPM-o: <c>use_tts_template</c>).</param>
    /// <param name="stopTokens">Tokens that end a spoken answer (MiniCPM-o: <c>&lt;|tts_eos|&gt;</c>), where the vocabulary has them.</param>
    /// <param name="speakStreaming">
    /// Speaks the answer from its rows as they become final (<see cref="ChatAnswerStream"/>) → audio chunks; started with the first row (the answer's, or the
    /// prompt's with <paramref name="includesPrompt"/>).
    /// </param>
    /// <param name="includesPrompt">Whether the stream carries the prompt's rows ahead of the answer's (#1194, Qwen2.5-Omni's talker); the prompt is then
    /// computed in full (no prefix-cache reuse) and its layout is <see cref="ChatAnswerStream.Prompt"/>.</param>
    /// <param name="systemPrompt">The system prompt a spoken answer needs when the conversation has none (Qwen2.5-Omni's), or <see langword="null"/>.</param>
    internal ChatSpokenAnswer(string voice, int sampleRate, IReadOnlyDictionary<string, object?> templateContext, IReadOnlyList<string> stopTokens,
        Func<ChatAnswerStream, CancellationToken, IAsyncEnumerable<AudioBuffer>> speakStreaming, bool includesPrompt = false, string? systemPrompt = null)
    {
        ArgumentNullException.ThrowIfNull(speakStreaming);
        Voice = voice;
        SampleRate = sampleRate;
        TemplateContext = templateContext;
        StopTokens = stopTokens;
        _speakStreaming = speakStreaming;
        _stream = new ChatAnswerStream();
        IncludesPrompt = includesPrompt;
        SystemPrompt = systemPrompt;
    }

    /// <summary>
    /// The longest the language model yields the device to the voice's first audio (<see cref="IHiddenStateSink.HoldsGeneration"/>, #1424): from when the voice
    /// takes its first text chunk; zero (or less) never holds. Null (default): the serving model's <see cref="ModelServiceOptions.SpokenFirstAudioHold"/>, else
    /// 1 s. Set it before the answer is passed in <see cref="ChatRequest.Speech"/>. The feature toggle <c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c> overrides it
    /// for the process (measurements; read when the answer is created). With the batching engine of Sharplight Server, how much of the device a holding answer
    /// gets while other requests run is that engine's setting.
    /// </summary>
    public TimeSpan? FirstAudioHold { get; set; }

    /// <summary>The default hold when <see cref="FirstAudioHold"/> is null and the serving model sets none.</summary>
    internal static readonly TimeSpan DefaultFirstAudioHold = TimeSpan.FromSeconds(1);

    /// <summary>The serving model's <see cref="ModelServiceOptions.SpokenFirstAudioHold"/>, set by the <see cref="ModelService"/> that starts the request.</summary>
    internal TimeSpan? ServiceFirstAudioHold { get; set; }

    /// <summary>The hold forced for the process when the answer was created (<c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c>), or null.</summary>
    private readonly TimeSpan? _processHold = ProcessOverrides.SpokenFirstAudioHold;

    /// <summary>The hold in effect: the process override, else <see cref="FirstAudioHold"/>, else the serving model's, else 1 s.</summary>
    internal TimeSpan FirstAudioHoldInEffect => _processHold ?? FirstAudioHold ?? ServiceFirstAudioHold ?? DefaultFirstAudioHold;

    /// <summary>Whether the answer is spoken while its text is generated.</summary>
    internal bool Streams => _stream is not null;

    /// <summary>The voice the answer is spoken with.</summary>
    public string Voice { get; }

    /// <summary>The sample rate of the audio.</summary>
    public int SampleRate { get; }

    /// <summary>Chat-template variables of the prompt.</summary>
    internal IReadOnlyDictionary<string, object?> TemplateContext { get; }

    /// <summary>Tokens that end the answer.</summary>
    internal IReadOnlyList<string> StopTokens { get; }

    /// <summary>Whether the voice speaks from the prompt's rows too (<see cref="IHiddenStateSink.IncludesPrompt"/>).</summary>
    internal bool IncludesPrompt { get; }

    /// <summary>The system prompt the answer needs when the conversation has none, or <see langword="null"/>.</summary>
    internal string? SystemPrompt { get; }

    /// <summary>
    /// The chat template a spoken answer's prompt is rendered with instead of the model's, or <see langword="null"/> for the model's (MiniCPM-o 2.6's
    /// <c>default_tts_chat_template</c>, whose generation prompt ends in <c>&lt;|spk_bos|&gt;&lt;|spk|&gt;&lt;|spk_eos|&gt;&lt;|tts_bos|&gt;</c>, #1162).
    /// </summary>
    internal Templating.ChatTemplate? Template { get; init; }

    /// <summary>
    /// The tokens whose hidden states arrived so far: the answer's generated tokens (the text the model speaks), preceded by the prompt's with
    /// <see cref="IncludesPrompt"/>.
    /// </summary>
    internal ReadOnlySpan<int> Tokens => _stream is not null ? _stream.Tokens : _tokens.AsSpan(0, _count);

    /// <summary>
    /// Records the prompt of the request the answer is attached to (<see cref="ModelService.Submit(ChatRequest, CancellationToken)"/>): its length, its rope positions (empty: the row index)
    /// and the rows media content fills.
    /// </summary>
    /// <param name="request">The engine request.</param>
    internal void SetPrompt(GenerationRequest request)
    {
        _prompt = ChatAnswerPrompt.Of(request);
        if (_stream is not null && IncludesPrompt)
        {
            _stream.Prompt = _prompt;
        }
    }

    /// <summary>
    /// The spoken answer, mono, in chunks as the model decodes them; ends after the answer, or without audio when the generation failed or was cancelled.
    /// Read it once. Each chunk is its own owner of the voice's (pooled) samples (docs/api/buffers.md): the reader disposes it; chunks still queued when the
    /// answer is disposed are disposed with it.
    /// </summary>
    /// <param name="cancellationToken">Stops reading (and speaking).</param>
    public async IAsyncEnumerable<AudioBuffer> ReadAudioAsync([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        using var stop = cancellationToken.Register(() => _stop.Cancel());
        await foreach (var chunk in _audio.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            yield return chunk;
        }
    }

    /// <summary>Stops speaking and disposes the chunks nobody read.</summary>
    public void Dispose()
    {
        Interlocked.Exchange(ref _completed, 1);
        _stream?.Complete(0, speak: false);
        _stop.Cancel();
        _audio.Writer.TryComplete();
        while (_audio.Reader.TryRead(out var chunk))
        {
            chunk.Dispose();
        }
    }

    bool IHiddenStateSink.IncludesPrompt => IncludesPrompt;

    /// <summary>
    /// A voice that speaks while the text is generated holds the generation from when it takes its first text chunk until its first audio is out (#1424), while
    /// it is not waiting for more text or once it has what that audio needs (<see cref="ChatAnswerStream.HoldGeneration"/>), and for at most <see cref="FirstAudioHold"/> (1 s by default; 0 = never). On one GPU each language-model step
    /// otherwise slows the voice's steps (Apple M6, MiniCPM-o 4.5: token2wav's first chunk 430 ms beside the decode steps instead of ~200 ms). The text has the
    /// time: its next chunk is needed only after the first audio chunk's second of speech.
    /// </summary>
    bool IHiddenStateSink.HoldsGeneration
        => _stream is { } stream && FirstAudioHoldInEffect is var hold && hold > TimeSpan.Zero && Volatile.Read(ref _firstAudio) == 0 && Volatile.Read(ref _completed) == 0
            && stream.Holds(out long since) && System.Diagnostics.Stopwatch.GetElapsedTime(since) < hold;

    void IHiddenStateSink.Rows(int position, ReadOnlySpan<int> tokens, ReadOnlySpan<float> hidden)
    {
        if (tokens.Length == 0 || Volatile.Read(ref _completed) != 0)
        {
            return;
        }

        if (_stream is not null)
        {
            _stream.Rows(position, tokens, hidden);
            if (Interlocked.Exchange(ref _speaking, 1) == 0)
            {
                _ = Task.Run(() => SpeakAsync(_speakStreaming!(_stream, _stop.Token)), CancellationToken.None);
            }

            return;
        }

        if (_width == 0)
        {
            _width = hidden.Length / tokens.Length;
        }

        int end = position + tokens.Length;
        if (end > _tokens.Length)
        {
            Array.Resize(ref _tokens, Math.Max(end, 2 * _tokens.Length));
        }

        if ((long)end * _width > _hidden.Length)
        {
            Array.Resize(ref _hidden, (int)Math.Max((long)end * _width, 2L * _hidden.Length));
        }

        tokens.CopyTo(_tokens.AsSpan(position));
        hidden[..(tokens.Length * _width)].CopyTo(_hidden.AsSpan(position * _width));
        if (position > _count)
        {
            // A gap (never expected: rows come in order) would speak zeros; keep the contiguous prefix only.
            return;
        }

        _count = Math.Max(_count, end);
    }

    void IHiddenStateSink.Complete(FinishReason reason, int fed, Exception? failure)
    {
        if (Interlocked.Exchange(ref _completed, 1) != 0)
        {
            return;
        }

        if (_stream is not null)
        {
            bool speak = reason is FinishReason.Stop or FinishReason.Length && fed > 0;
            _stream.Complete((IncludesPrompt ? _prompt.Rows : 0) + fed, speak);
            if (!speak || Volatile.Read(ref _speaking) == 0)
            {
                // Nothing (more) to say: what was spoken stays, the rest stops.
                _stop.Cancel();
                _audio.Writer.TryComplete(reason == FinishReason.Error ? failure : null);
            }

            return;
        }

        int prompt = IncludesPrompt ? _prompt.Rows : 0;
        int count = Math.Clamp(prompt + fed, 0, _count);
        if (reason is not (FinishReason.Stop or FinishReason.Length) || count <= prompt)
        {
            _audio.Writer.TryComplete(reason == FinishReason.Error ? failure : null);
            return;
        }

        _count = count;
        var rows = IncludesPrompt
            ? _prompt.Answer(_tokens[..count], _hidden[..(count * _width)], _width)
            : new ChatAnswerRows(_tokens[..count], _hidden[..(count * _width)], _width, 0) { PositionAxes = _prompt.PositionAxes, NextPosition = _prompt.NextPosition };
        _ = Task.Run(() => SpeakAsync(_speak!(rows, _stop.Token)), CancellationToken.None);
    }

    private async Task SpeakAsync(IAsyncEnumerable<AudioBuffer> audio)
    {
        try
        {
            await foreach (var chunk in audio.WithCancellation(_stop.Token).ConfigureAwait(false))
            {
                // The chunk goes to the reader (who disposes it), or is disposed here when it is empty or nobody reads any more.
                if (chunk.FrameCount == 0)
                {
                    chunk.Dispose();
                    continue;
                }

                if (!_audio.Writer.TryWrite(chunk))
                {
                    chunk.Dispose();
                }

                Volatile.Write(ref _firstAudio, 1);
            }

            _audio.Writer.TryComplete();
        }
        catch (OperationCanceledException) when (_stop.IsCancellationRequested)
        {
            _audio.Writer.TryComplete();
        }
        catch (Exception e)
        {
            _audio.Writer.TryComplete(e);
        }
    }
}
