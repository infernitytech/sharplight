using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Templating;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-o 2.6's own voice for its chat answers (#1162), as <c>MiniCPMO.chat(generate_audio=True)</c> / <c>_generate_mel_spec</c> make it: the prompt is rendered
/// with the release's <c>default_tts_chat_template</c>, whose assistant turn starts with <c>&lt;|spk_bos|&gt;&lt;|spk|&gt;&lt;|spk_eos|&gt;&lt;|tts_bos|&gt;</c>, and the
/// answer stops at <c>&lt;|tts_eos|&gt;</c>. The language model's final hidden state at <c>&lt;|spk|&gt;</c> (a prompt row, <c>_get_last_spk_embeds</c>) is the
/// speaker row, and the answer's text goes through the ChatTTS decoder (<see cref="MiniCpmoChatTts.Speak"/>, the release's sampling) to 24 kHz audio.
/// The decoder is loaded on the first spoken answer (or voice list) and lives as long as this object; answers are spoken one at a time.
/// </summary>
/// <remarks>
/// The audio comes as one chunk once the answer is complete: the decoder's codes, mel and Vocos run over the whole answer (the release's streaming form,
/// <c>streaming_generate</c>'s chunked mel with overlapping waveforms, is not implemented).
/// </remarks>
internal sealed class MiniCpmo26ChatSpeech : IChatSpeechOutput, IDisposable
{
    /// <summary>The single voice: the speaker row the language model gives at <c>&lt;|spk|&gt;</c>.</summary>
    public const string Voice = "default";

    /// <summary>The token whose final hidden state is the speaker row.</summary>
    public const string SpeakerToken = "<|spk|>";

    /// <summary>The token that ends a spoken answer.</summary>
    public const string EndToken = "<|tts_eos|>";

    /// <summary>
    /// The release's <c>MiniCPMO.default_tts_chat_template</c> (modeling_minicpmo.py): plain ChatML without a default system prompt, the generation prompt opening
    /// the speaker and TTS spans.
    /// </summary>
    internal const string TtsChatTemplate = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}"
        + "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n<|spk_bos|><|spk|><|spk_eos|><|tts_bos|>' }}{% endif %}";

    private static readonly Dictionary<string, object?> s_templateContext = new(StringComparer.Ordinal);
    private static readonly ChatTemplate s_template = new(TtsChatTemplate, null, "<|im_end|>");

    private readonly Func<CancellationToken, TaskModel> _load;
    private readonly ITokenizer _tokenizer;
    private readonly int _speakerId;
    private readonly CancellationToken _lifetime;
    private readonly Lock _gate = new();
    private Task<Loaded>? _loadTask;
    private bool _disposed;

    /// <summary>Creates the voice; nothing is loaded yet.</summary>
    /// <param name="tokenizer">The language model's tokenizer (decodes the spoken text; finds <c>&lt;|spk|&gt;</c>).</param>
    /// <param name="load">Loads the TTS model (<see cref="MiniCpmoChatTtsAdapter"/>) with the model's lifetime token (the caller's load token, not a request's).</param>
    /// <param name="lifetime">The chat model's lifetime token, passed to <paramref name="load"/>.</param>
    /// <exception cref="NotSupportedException">The vocabulary has no <c>&lt;|spk|&gt;</c> or <c>&lt;|tts_eos|&gt;</c> (<see cref="Speaks"/>).</exception>
    public MiniCpmo26ChatSpeech(ITokenizer tokenizer, Func<CancellationToken, TaskModel> load, CancellationToken lifetime)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(load);
        if (!Speaks(tokenizer))
        {
            throw new NotSupportedException($"The language model's vocabulary has no {SpeakerToken} / {EndToken}: it is not MiniCPM-o 2.6.");
        }

        _tokenizer = tokenizer;
        _speakerId = tokenizer.TokenId(SpeakerToken)!.Value;
        _load = load;
        _lifetime = lifetime;
    }

    /// <summary>Whether a language model with <paramref name="tokenizer"/> can drive the voice (its vocabulary has <c>&lt;|spk|&gt;</c> and <c>&lt;|tts_eos|&gt;</c>).</summary>
    /// <param name="tokenizer">The language model's tokenizer.</param>
    public static bool Speaks(ITokenizer tokenizer) => tokenizer.TokenId(SpeakerToken) is not null && tokenizer.TokenId(EndToken) is not null;

    /// <inheritdoc/>
    public string DefaultVoice => Voice;

    /// <inheritdoc/>
    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(VoiceLibrary? library = null, CancellationToken cancellationToken = default) => ValueTask.FromResult<IReadOnlyList<string>>([Voice]);

    /// <inheritdoc/>
    public async ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        voice ??= DefaultVoice;
        if (voice != Voice)
        {
            throw new ArgumentException($"The model has no voice '{voice}'; it has {Voice}.", nameof(voice));
        }

        var loaded = await LoadAsync(cancellationToken).ConfigureAwait(false);
        return new ChatSpokenAnswer(voice, loaded.Decoder.SampleRate, s_templateContext, [EndToken], (rows, ct) => SpeakAsync(loaded, rows, ct), includesPrompt: true)
        {
            Template = s_template,
        };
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

    /// <summary>The speaker row of an answer: the final hidden state of the prompt's last <c>&lt;|spk|&gt;</c>.</summary>
    /// <param name="rows">The answer's rows, prompt included.</param>
    /// <param name="speakerId">The id of <c>&lt;|spk|&gt;</c>.</param>
    /// <exception cref="InvalidOperationException">The prompt has no <c>&lt;|spk|&gt;</c>.</exception>
    internal static float[] SpeakerRow(ChatAnswerRows rows, int speakerId)
    {
        int at = Array.LastIndexOf(rows.Tokens, speakerId, Math.Max(0, rows.PromptRows - 1), rows.PromptRows);
        if (at < 0)
        {
            throw new InvalidOperationException($"The spoken answer's prompt has no {SpeakerToken} token.");
        }

        return rows.Hidden.AsSpan(at * rows.Width, rows.Width).ToArray();
    }

    /// <summary>The spoken text of an answer: its generated tokens decoded, up to <c>&lt;|tts_eos|&gt;</c>, as <c>_generate_mel_spec</c> cuts it.</summary>
    /// <param name="tokenizer">The language model's tokenizer.</param>
    /// <param name="rows">The answer's rows, prompt included.</param>
    internal static string SpokenText(ITokenizer tokenizer, ChatAnswerRows rows)
    {
        string text = tokenizer.Decode(rows.Tokens.AsSpan(rows.PromptRows), skipSpecial: false);
        int end = text.IndexOf(EndToken, StringComparison.Ordinal);
        if (end >= 0)
        {
            text = text[..end];
        }

        int start = text.LastIndexOf("<|tts_bos|>", StringComparison.Ordinal);
        return (start >= 0 ? text[(start + "<|tts_bos|>".Length)..] : text).Trim();
    }

    private async IAsyncEnumerable<AudioBuffer> SpeakAsync(Loaded loaded, ChatAnswerRows rows, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var speaker = SpeakerRow(rows, _speakerId);
        string text = SpokenText(_tokenizer, rows);
        if (text.Length == 0)
        {
            yield break;
        }

        if (speaker.Length != loaded.Decoder.LlmHiddenSize)
        {
            throw new InvalidOperationException($"The language model's hidden width {speaker.Length} is not the TTS projector's {loaded.Decoder.LlmHiddenSize}.");
        }

        var tts = loaded.Decoder;
        var samples = await Task.Run(() => tts.Speak(text, speaker, tts.DefaultSampling, cancellationToken), cancellationToken).ConfigureAwait(false);
        if (samples.Length > 0)
        {
            yield return AudioBuffer.CopyOf(samples, tts.SampleRate, 1, loaded.Model.BufferPool);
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

    private static Loaded Create(TaskModel model)
    {
        try
        {
            if (!MiniCpmoChatTts.Handles(model))
            {
                throw new NotSupportedException("The chat model's speech model is not MiniCPM-o 2.6's TTS folder (minicpmo_chattts).");
            }

            return new Loaded(model, new MiniCpmoChatTts(model));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>The loaded speech model.</summary>
    private sealed record Loaded(TaskModel Model, MiniCpmoChatTts Decoder) : IDisposable
    {
        public void Dispose()
        {
            Decoder.Dispose();
            Model.Dispose();
        }
    }
}
