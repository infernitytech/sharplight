using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>
/// Qwen2.5-Omni's own voice for its chat answers (#1029), as <c>Qwen2_5OmniForConditionalGeneration.generate</c> speaks: the conversation gets the release's
/// speech system prompt (<see cref="SystemPrompt"/>) unless it has a system turn of its own; the thinker's final hidden states and input embeddings of the whole turn
/// (prompt and answer, media rows without their embedding) and its M-RoPE positions go to the talker (<see cref="Qwen25OmniTalker"/>), whose codes token2wav
/// (<see cref="Qwen25OmniToken2Wav"/>) decodes in chunks while they are generated (<see cref="Qwen25OmniToken2WavStream"/>). The talker and token2wav are loaded on
/// the first spoken answer (or voice list) and live as long as this object; answers are spoken one at a time.
/// </summary>
internal sealed class Qwen25OmniChatSpeech : ISampledChatSpeechOutput, IDisposable
{
    /// <summary>The system prompt the releases need for speech output (transformers warns without it, and the voice degrades).</summary>
    public const string SystemPrompt = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, "
        + "as well as generating text and speech.";

    /// <summary>
    /// The source metadata key (after the architecture, <c>qwen2vl.speech.qwen25_omni_talker</c>) that marks a Qwen2.5-Omni thinker whose release has the talker
    /// (true); <see cref="Speaks"/> reads it.
    /// </summary>
    public const string TalkerKey = "speech.qwen25_omni_talker";

    /// <summary>The thinker's token embedding table (<c>embed_tokens</c>).</summary>
    private const string EmbeddingWeight = "token_embedding.weight";

    private static readonly Dictionary<string, object?> s_noContext = new(StringComparer.Ordinal);

    private readonly WeightInfo _embeddings;
    private readonly Func<CancellationToken, (TaskModel Talker, TaskModel Decoder)> _load;
    private readonly CancellationToken _lifetime;
    private readonly Lock _gate = new();
    private Task<Loaded>? _loadTask;
    private bool _disposed;

    /// <summary>Creates the voice; nothing is loaded yet.</summary>
    /// <param name="thinker">The chat model (Qwen2.5-Omni's thinker), whose token embedding rows the talker reads.</param>
    /// <param name="load">Loads the talker and token2wav with the model's lifetime token (the caller's load token, not a request's).</param>
    /// <param name="lifetime">The chat model's lifetime token, passed to <paramref name="load"/>.</param>
    public Qwen25OmniChatSpeech(ModelDefinition thinker, Func<CancellationToken, (TaskModel Talker, TaskModel Decoder)> load, CancellationToken lifetime)
    {
        ArgumentNullException.ThrowIfNull(thinker);
        ArgumentNullException.ThrowIfNull(load);
        _embeddings = thinker.Weights.TryGetValue(EmbeddingWeight, out var table)
            ? table
            : throw new NotSupportedException($"The chat model has no {EmbeddingWeight}, which Qwen2.5-Omni's talker reads.");
        _load = load;
        _lifetime = lifetime;
    }

    /// <inheritdoc/>
    public string DefaultVoice => Qwen25OmniToken2Wav.DefaultVoice;

    /// <summary>Whether a chat model is a Qwen2.5-Omni thinker that speaks through its release's talker (<see cref="TalkerKey"/>).</summary>
    /// <param name="definition">The chat model's definition.</param>
    public static bool Speaks(ModelDefinition definition)
        => definition.SourceMetadata.TryGetValue($"{definition.Architecture}.{TalkerKey}", out var value) && value is true or "true" or "True";

    /// <summary>The talker's sampling of the answers (<see langword="null"/>: the release's, <see cref="Qwen25OmniTalker.DefaultSampling"/>).</summary>
    public SamplingOptions? TalkerSampling { get; init; }

    /// <inheritdoc/>
    /// <remarks>The release's voices (<c>spk_dict.pt</c>); the model takes no voices from recordings, so <paramref name="library"/> is not read.</remarks>
    public async ValueTask<IReadOnlyList<string>> GetVoicesAsync(VoiceLibrary? library = null, CancellationToken cancellationToken = default)
        => (await LoadAsync(cancellationToken).ConfigureAwait(false)).Decoder.Voices;

    /// <inheritdoc/>
    /// <remarks>Only the release's voices; <paramref name="library"/> is not read (the model takes no voices from recordings).</remarks>
    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
        => BeginAnswerAsync(voice, TalkerSampling, cancellationToken);

    /// <summary>Starts a spoken answer with the talker's sampling given per answer (a seeded conversation).</summary>
    /// <param name="voice">The voice (case-insensitive), or <see langword="null"/> for <see cref="DefaultVoice"/>.</param>
    /// <param name="sampling">The talker's sampling, or <see langword="null"/> for the release's.</param>
    /// <param name="cancellationToken">Cancels a load.</param>
    /// <exception cref="ArgumentException">The model has no voice <paramref name="voice"/>.</exception>
    public async ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice, SamplingOptions? sampling, CancellationToken cancellationToken = default)
    {
        var loaded = await LoadAsync(cancellationToken).ConfigureAwait(false);
        string name = voice ?? DefaultVoice;
        string resolved = loaded.Decoder.Voices.FirstOrDefault(v => string.Equals(v, name, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException($"The model has no voice '{name}'; it has {string.Join(", ", loaded.Decoder.Voices)}.", nameof(voice));
        return new ChatSpokenAnswer(resolved, loaded.Decoder.SampleRate, s_noContext, [], (rows, ct) => SpeakAsync(loaded, resolved, rows, sampling, ct),
            includesPrompt: true, systemPrompt: SystemPrompt);
    }

    /// <inheritdoc/>
    /// <remarks>Left at its defaults the release's sampling (<see cref="TalkerSampling"/>, else <see cref="Qwen25OmniTalker.DefaultSampling"/>), with the caller's seed.</remarks>
    ValueTask<ChatSpokenAnswer> ISampledChatSpeechOutput.BeginAnswerAsync(string? voice, SamplingOptions requested, CancellationToken cancellationToken)
        => BeginAnswerAsync(voice, ConversationSampling(requested), cancellationToken);

    // The talker's sampling of a conversation: the requested one when set, else the release's (with the caller's seed).
    private SamplingOptions? ConversationSampling(SamplingOptions requested)
    {
        if (requested with { Seed = null } != new SamplingOptions())
        {
            return requested;
        }

        return requested.Seed is { } seed
            ? (TalkerSampling ?? new SamplingOptions { Temperature = 0.9f, TopK = 40, TopP = 0.8f, MinP = 0f, RepetitionPenalty = 1.05f }) with { Seed = seed }
            : TalkerSampling;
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
    /// The talker's input of a turn: the thinker's hidden states and input embeddings (zero on media rows) of the prompt and the fed answer tokens, and the
    /// prompt's positions followed by the two text positions of the voice's bos row and the first answer row.
    /// </summary>
    internal (Qwen25OmniTalkerInput Input, int[] Positions, int Axes) TalkerInput(Qwen25OmniTalker talker, ChatAnswerRows rows, string voice)
    {
        int e = talker.EmbeddingSize;
        if (rows.Width != e)
        {
            throw new InvalidOperationException($"The thinker's hidden states are {rows.Width} wide; the talker takes {e}.");
        }

        var embeddings = InputEmbeddings(_embeddings, rows.Tokens, rows.MediaRows, e);
        var input = talker.Input(rows.Hidden, embeddings, rows.PromptRows, voice);
        int axes = rows.PositionAxes;
        var positions = new int[(rows.PromptRows + 2) * axes];
        rows.PromptPositions.AsSpan(0, rows.PromptRows * axes).CopyTo(positions);
        positions.AsSpan(rows.PromptRows * axes, axes).Fill(rows.NextPosition);
        positions.AsSpan((rows.PromptRows + 1) * axes, axes).Fill(rows.NextPosition + 1);
        return (input, positions, axes);
    }

    /// <summary>
    /// The thinker's input embeddings of a turn's tokens (zero on media rows), read from the embedding table row by row (#1216): each distinct token of the turn
    /// is read once and copied to its other rows, and nothing is kept after the turn — a cache living as long as the chat model would grow toward the whole
    /// table (vocabulary × hidden floats, ~1.2 GB on the 3B) on a long-running server, outside the model's footprint.
    /// </summary>
    /// <param name="table">The token embedding table ([vocabulary, width], f32 / f16 / bf16).</param>
    /// <param name="tokens">The turn's tokens.</param>
    /// <param name="mediaRows">Which rows are media (left zero); shorter than <paramref name="tokens"/> when the turn ends in text.</param>
    /// <param name="width">The embedding width.</param>
    internal static float[] InputEmbeddings(WeightInfo table, ReadOnlySpan<int> tokens, ReadOnlySpan<bool> mediaRows, int width)
    {
        var embeddings = new float[tokens.Length * width];
        var first = new Dictionary<int, int>();
        for (int i = 0; i < tokens.Length; i++)
        {
            if (i < mediaRows.Length && mediaRows[i])
            {
                continue;
            }

            var target = embeddings.AsSpan(i * width, width);
            if (first.TryGetValue(tokens[i], out int row))
            {
                embeddings.AsSpan(row * width, width).CopyTo(target);
            }
            else
            {
                WeightConversions.ReadFloats(table, (long)tokens[i] * width, width).CopyTo(target);
                first[tokens[i]] = i;
            }
        }

        return embeddings;
    }

    /// <summary>The audio of an answer: the talker's codes stream into token2wav through a channel as they are chosen.</summary>
    private async IAsyncEnumerable<AudioBuffer> SpeakAsync(Loaded loaded, string voice, ChatAnswerRows rows, SamplingOptions? sampling,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var codes = Channel.CreateUnbounded<int>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        var talker = loaded.Talker;
        var producer = Task.Run(() =>
        {
            try
            {
                var (input, positions, axes) = TalkerInput(talker, rows, voice);
                talker.Codes(input, positions, axes, sampling ?? talker.DefaultSampling, cancellationToken: cancellationToken, produced: c => codes.Writer.TryWrite(c));
                codes.Writer.TryComplete();
            }
            catch (Exception e)
            {
                codes.Writer.TryComplete(e);
            }
        }, CancellationToken.None);
        try
        {
            await foreach (var chunk in loaded.Decoder.DecodeStreamingAsync(codes.Reader.ReadAllAsync(cancellationToken), voice, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
        finally
        {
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

    private static Loaded Create((TaskModel Talker, TaskModel Decoder) models)
    {
        try
        {
            if (!Qwen25OmniTalker.Handles(models.Talker) || !Qwen25OmniToken2Wav.Handles(models.Decoder))
            {
                throw new NotSupportedException("The chat model's speech models are not Qwen2.5-Omni's talker and token2wav.");
            }

            return new Loaded(models.Talker, new Qwen25OmniTalker(models.Talker), models.Decoder, new Qwen25OmniToken2Wav(models.Decoder));
        }
        catch
        {
            models.Talker.Dispose();
            models.Decoder.Dispose();
            throw;
        }
    }

    /// <summary>The loaded speech models.</summary>
    private sealed record Loaded(TaskModel TalkerModel, Qwen25OmniTalker Talker, TaskModel DecoderModel, Qwen25OmniToken2Wav Decoder) : IDisposable
    {
        public void Dispose()
        {
            Talker.Dispose();
            Decoder.Dispose();
            TalkerModel.Dispose();
            DecoderModel.Dispose();
        }
    }
}
