using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 4.5's own voice for its chat answers (#1058): the prompt ends in <c>&lt;|tts_bos|&gt;</c> (the template's <c>use_tts_template</c>, thinking off) and the
/// answer stops at <c>&lt;|tts_eos|&gt;</c>, as <c>MiniCPMO.chat(generate_audio=True)</c> asks for it; the language model's final hidden states of the answer tokens
/// condition the TTS model (<see cref="MiniCpmoTts"/>), whose S3 tokens (after the silence prefix) token2wav (<see cref="MiniCpmoToken2Wav"/>) decodes chunk by chunk
/// as they are generated. By default the answer is spoken in MiniCPM-o's streaming mode (#1158, <c>MiniCPMO.streaming_generate</c>): the text goes to the TTS model
/// in chunks of <see cref="MiniCpmoTts.StreamingTextChunk"/> tokens while the language model still generates it (<see cref="MiniCpmoTts.StreamSpeechTokens"/>), so
/// the first audio follows the first chunk instead of the whole answer. Both models are loaded on the first spoken answer (or voice list) and live as long as this
/// object; answers are spoken one at a time.
/// </summary>
internal sealed class MiniCpmoChatSpeech : IChatSpeechOutput, IDisposable
{
    private static readonly Dictionary<string, object?> s_templateContext = new(StringComparer.Ordinal) { ["use_tts_template"] = true, ["enable_thinking"] = false };

    private readonly Func<CancellationToken, (TaskModel Generator, TaskModel Decoder)> _load;
    private readonly CancellationToken _lifetime;
    private readonly VoiceLibrary? _library;
    private readonly bool _streaming;
    private readonly int _lead;
    private readonly Lock _gate = new();
    private Task<Loaded>? _loadTask;
    private bool _disposed;

    /// <summary>Creates the voice; nothing is loaded yet.</summary>
    /// <param name="load">Loads the TTS model and token2wav with the model's lifetime token (the caller's load token, not a request's).</param>
    /// <param name="lifetime">The chat model's lifetime token, passed to <paramref name="load"/>.</param>
    /// <param name="library">
    /// Where voices taken from recordings are saved and found by name (token2wav voices, <see cref="MiniCpmoToken2Wav.VoiceFamily"/>; streamed from the file), or
    /// <see langword="null"/> to keep them in memory.
    /// </param>
    /// <param name="streaming">Whether answers are spoken while their text is generated (the streaming mode); false speaks each answer after its whole text.</param>
    /// <param name="lead">
    /// How many speech tokens the TTS model may run ahead of token2wav (<see cref="DefaultLead"/>; 0 = unbounded). The TTS model generates tokens far faster
    /// than token2wav decodes them, and both share the device: unbounded, it keeps stepping through token2wav's first chunk and delays the first audio (#1207).
    /// </param>
    public MiniCpmoChatSpeech(
        Func<CancellationToken, (TaskModel Generator, TaskModel Decoder)> load, CancellationToken lifetime, VoiceLibrary? library = null, bool streaming = true,
        int lead = DefaultLead)
    {
        ArgumentNullException.ThrowIfNull(load);
        ArgumentOutOfRangeException.ThrowIfNegative(lead);
        _load = load;
        _lifetime = lifetime;
        _library = library;
        _streaming = streaming;
        _lead = lead;
    }

    /// <summary>
    /// The speech tokens the TTS model may produce ahead of token2wav by default: one chunk (<see cref="MiniCpmoToken2Wav.ChunkTokens"/>), so the next chunk is
    /// ready when token2wav finishes one, and the TTS model waits instead of competing with token2wav for the device.
    /// </summary>
    public const int DefaultLead = MiniCpmoToken2Wav.ChunkTokens;

    /// <inheritdoc/>
    public string DefaultVoice => MiniCpmoToken2Wav.DefaultVoice;

    /// <inheritdoc/>
    public string? VoiceArchitecture => MiniCpmoToken2Wav.VoiceFamily;

    /// <inheritdoc/>
    /// <remarks>
    /// Without a library (the caller's, else the model's) token2wav's voices; with one its built-in voices and the library's saved token2wav voices (never another
    /// library's: saved voices are not registered in token2wav's voice table, #1222).
    /// </remarks>
    public async ValueTask<IReadOnlyList<string>> GetVoicesAsync(VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        var decoder = (await LoadAsync(cancellationToken).ConfigureAwait(false)).Decoder;
        library ??= _library;
        return library is null ? decoder.Voices
            : [.. decoder.BuiltInVoices.Union(library.List(MiniCpmoToken2Wav.VoiceFamily), StringComparer.Ordinal).Order(StringComparer.Ordinal)];
    }

    /// <inheritdoc/>
    /// <remarks>
    /// token2wav's prompt pass. With a library (the caller's, else the model's) the voice is only saved there (<see cref="MiniCpmoToken2Wav.TakeVoiceAsync"/>) and
    /// streamed from its file by each answer that names it; without one it joins token2wav's voices in memory (<see cref="MiniCpmoToken2Wav.CreateVoiceAsync"/>).
    /// </remarks>
    public async Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        var decoder = (await LoadAsync(cancellationToken).ConfigureAwait(false)).Decoder;
        library ??= _library;
        if (library is null)
        {
            return await decoder.CreateVoiceAsync(name, recording, cancellationToken: cancellationToken).ConfigureAwait(false);
        }

        library.EnsureRoomFor(name);   // before the prompt pass; the save checks again with the voice's size
        var profile = await decoder.TakeVoiceAsync(name, recording, cancellationToken).ConfigureAwait(false);
        await Task.Run(() => library.Save(profile), CancellationToken.None).ConfigureAwait(false);
        return profile;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With a library (the caller's, else the model's) a voice other than a built-in one is the library's saved token2wav voice, read for this answer only (the
    /// estimator's caches streamed from the file); nothing is registered by name, so libraries holding voices of the same name stay apart (#1222).
    /// </remarks>
    public async ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        var loaded = await LoadAsync(cancellationToken).ConfigureAwait(false);
        voice ??= DefaultVoice;
        library ??= _library;
        MiniCpmoToken2WavVoice? cache;
        if (library is null)
        {
            cache = loaded.Decoder.Voices.Contains(voice) ? loaded.Decoder.VoiceOf(voice) : null;
        }
        else if (loaded.Decoder.BuiltInVoices.Contains(voice, StringComparer.Ordinal))
        {
            cache = loaded.Decoder.VoiceOf(voice);
        }
        else
        {
            var saved = library;
            cache = await Task.Run(() => saved.ArchitectureOf(voice) == MiniCpmoToken2Wav.VoiceFamily ? loaded.Decoder.OpenVoice(saved, voice) : null, cancellationToken)
                .ConfigureAwait(false);
        }

        if (cache is null)
        {
            var voices = await GetVoicesAsync(library, cancellationToken).ConfigureAwait(false);
            throw new ArgumentException($"The model has no voice '{voice}'; it has {string.Join(", ", voices)}.", nameof(voice));
        }

        return _streaming
            ? new ChatSpokenAnswer(voice, loaded.Decoder.SampleRate, s_templateContext, ["<|tts_eos|>"], (stream, ct) => SpeakStreamingAsync(loaded, cache, _lead, stream, ct))
            : new ChatSpokenAnswer(voice, loaded.Decoder.SampleRate, s_templateContext, ["<|tts_eos|>"], (rows, ct) => SpeakAsync(loaded, cache, _lead, rows.Tokens, rows.Hidden, ct));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Task<Loaded>? load;
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            load = _loadTask;
        }

        // A load still running is released when it ends.
        load?.ContinueWith(t =>
        {
            if (t.IsCompletedSuccessfully)
            {
                t.Result.Dispose();
            }
        }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
    }

    /// <summary>
    /// The audio of an answer: the TTS model's tokens (seeded by nothing: the release's sampling) stream into token2wav through a channel, with the silence prefix
    /// MiniCPM-o puts before each turn's tokens.
    /// </summary>
    private static IAsyncEnumerable<AudioBuffer> SpeakAsync(
        Loaded loaded, MiniCpmoToken2WavVoice voice, int lead, int[] tokens, float[] hidden, CancellationToken cancellationToken)
        => DecodeAsync(loaded, voice, lead, (produced, ct) => loaded.Generator.SpeechTokens(loaded.Generator.Condition(tokens, hidden), loaded.Generator.DefaultSampling,
            cancellationToken: ct, produced: produced), null, cancellationToken);

    /// <summary>
    /// The audio of an answer in the streaming mode: the answer's final rows go to the TTS model in text chunks as the language model produces them (the thread
    /// waits for each), and its tokens stream into token2wav.
    /// </summary>
    private static IAsyncEnumerable<AudioBuffer> SpeakStreamingAsync(
        Loaded loaded, MiniCpmoToken2WavVoice voice, int lead, ChatAnswerStream stream, CancellationToken cancellationToken)
        => DecodeAsync(loaded, voice, lead, (produced, ct) => loaded.Generator.StreamSpeechTokens(TextChunks(stream, ct), loaded.Generator.DefaultSampling,
            cancellationToken: ct, produced: produced), stream.HoldGeneration, cancellationToken);

    private static IEnumerable<(int[] Tokens, float[] Hidden, bool Last)> TextChunks(ChatAnswerStream stream, CancellationToken cancellationToken)
    {
        while (stream.TryNext(MiniCpmoTts.StreamingTextChunk, cancellationToken, out var tokens, out var hidden, out bool last))
        {
            yield return (tokens, hidden, last);
            if (last)
            {
                yield break;
            }
        }
    }

    /// <summary>
    /// Runs <paramref name="generate"/> (which reports each speech token) on a worker thread and decodes its tokens, after the silence prefix, as they come. With a
    /// <paramref name="lead"/> the worker waits while that many tokens wait for token2wav (which takes them between its chunks). <paramref name="firstChunkReady"/>
    /// runs once token2wav's first chunk has its tokens (the streaming mode's hold of the language model's steps, #1424).
    /// </summary>
    private static async IAsyncEnumerable<AudioBuffer> DecodeAsync(Loaded loaded, MiniCpmoToken2WavVoice voice, int lead, Action<Action<int>, CancellationToken> generate,
        Action? firstChunkReady, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var tts = loaded.Generator;
        var prefix = tts.WithSilence([]);
        var codes = lead == 0 ? Channel.CreateUnbounded<int>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true })
            : Channel.CreateBounded<int>(new BoundedChannelOptions(Math.Max(lead, prefix.Length)) { SingleReader = true, SingleWriter = true, FullMode = BoundedChannelFullMode.Wait });
        // Stops a worker waiting on a full channel when the decoding ends early (a failure, or the reader stops).
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var token = stop.Token;
        // A thread of its own: in the streaming mode it waits for the language model's text between chunks, and for token2wav with a lead.
        var producer = Task.Factory.StartNew(() =>
        {
            int firstChunk = MiniCpmoToken2Wav.ChunkTokens + loaded.Decoder.LookaheadTokens;
            int written = 0;
            void Write(int code)
            {
                if (++written == firstChunk)
                {
                    firstChunkReady?.Invoke();
                }

                if (!codes.Writer.TryWrite(code))
                {
                    codes.Writer.WriteAsync(code, token).AsTask().GetAwaiter().GetResult();
                }
            }

            try
            {
                foreach (int silence in prefix)
                {
                    Write(silence);
                }

                generate(Write, token);
                codes.Writer.TryComplete();
            }
            catch (Exception e)
            {
                codes.Writer.TryComplete(e);
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        try
        {
            await foreach (var chunk in loaded.Decoder.DecodeStreamingAsync(codes.Reader.ReadAllAsync(cancellationToken), voice, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
        finally
        {
            await stop.CancelAsync().ConfigureAwait(false);
            await producer.ConfigureAwait(false);
        }
    }

    private Task<Loaded> LoadAsync(CancellationToken cancellationToken)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_loadTask is { IsFaulted: true } or { IsCanceled: true })
            {
                _loadTask = null;   // a failed load is tried again by the next request
            }

            // The load runs with the model's lifetime token; a request that stops waiting leaves it to finish for the next one.
            _loadTask ??= Task.Run(() => Create(_load(_lifetime)), CancellationToken.None);
            return _loadTask.WaitAsync(cancellationToken);
        }
    }

    private static Loaded Create((TaskModel Generator, TaskModel Decoder) models)
    {
        try
        {
            if (!MiniCpmoTts.Handles(models.Generator) || !MiniCpmoToken2Wav.Handles(models.Decoder))
            {
                throw new NotSupportedException("The chat model's speech models are not MiniCPM-o 4.5's TTS GGUF and token2wav set.");
            }

            return new Loaded(models.Generator, new MiniCpmoTts(models.Generator), models.Decoder, new MiniCpmoToken2Wav(models.Decoder));
        }
        catch
        {
            models.Generator.Dispose();
            models.Decoder.Dispose();
            throw;
        }
    }

    /// <summary>The loaded speech models.</summary>
    private sealed record Loaded(TaskModel GeneratorModel, MiniCpmoTts Generator, TaskModel DecoderModel, MiniCpmoToken2Wav Decoder) : IDisposable
    {
        public void Dispose()
        {
            Generator.Dispose();
            Decoder.Dispose();
            GeneratorModel.Dispose();
            DecoderModel.Dispose();
        }
    }
}
