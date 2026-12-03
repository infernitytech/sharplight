using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat model's own voice for tests (#1058): speaks each answer token as one 10-sample chunk at 16 kHz (value = token / 256) and records the tokens and hidden
/// states it got. Its template context sets <c>use_tts_template</c>. With <see cref="IncludesPrompt"/> (Qwen2.5-Omni's talker, #1029) it also gets the prompt's rows
/// and asks for a system prompt; <see cref="Rows"/> keeps what it got. With <see cref="StreamingChunk"/> it speaks while the text is generated (#1158): it reads
/// the answer's final rows in chunks of that many tokens and records each chunk in <see cref="Chunks"/> (the whole answer still goes to <see cref="Spoken"/>).
/// </summary>
internal sealed class FakeChatSpeechOutput : IChatSpeechOutput
{
    public const int Rate = 16000;

    public string DefaultVoice => "default";

    public List<(int[] Tokens, float[] Hidden, string Voice)> Spoken { get; } = [];

    public List<ChatAnswerRows> Rows { get; } = [];

    public bool IncludesPrompt { get; init; }

    /// <summary>The text chunk size of the streaming mode, or 0 to speak after the whole text.</summary>
    public int StreamingChunk { get; init; }

    /// <summary>The chunks the streaming mode read: tokens and whether the chunk was the last.</summary>
    public List<(int[] Tokens, bool Last)> Chunks { get; } = [];

    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(CancellationToken cancellationToken = default) => new(["default", "warm"]);

    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, CancellationToken cancellationToken = default)
    {
        voice ??= DefaultVoice;
        if (voice is not ("default" or "warm"))
        {
            throw new ArgumentException($"The model has no voice '{voice}'.", nameof(voice));
        }

        var context = new Dictionary<string, object?> { ["use_tts_template"] = true };
        return new(StreamingChunk > 0
            ? new ChatSpokenAnswer(voice, Rate, context, ["<|tts_eos|>"], (stream, ct) => SpeakStreamingAsync(stream, voice, ct))
            : new ChatSpokenAnswer(voice, Rate, context, ["<|tts_eos|>"], (rows, ct) => SpeakAsync(rows, voice, ct), IncludesPrompt, IncludesPrompt ? "Speak." : null));
    }

    private async IAsyncEnumerable<AudioBuffer> SpeakStreamingAsync(ChatAnswerStream stream, string voice, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var tokens = new List<int>();
        var hidden = new List<float>();
        while (true)
        {
            // The voice's worker waits for the text (MiniCpmoChatSpeech runs this on a thread of its own).
            var (ok, chunk, rows, last) = await Task.Run(() => (stream.TryNext(StreamingChunk, cancellationToken, out var t, out var h, out bool l), t, h, l), cancellationToken);
            if (!ok)
            {
                break;
            }

            lock (Spoken)
            {
                Chunks.Add((chunk, last));
            }

            tokens.AddRange(chunk);
            hidden.AddRange(rows);
            foreach (int token in chunk)
            {
                yield return new AudioBuffer(Enumerable.Repeat(token / 256f, 10).ToArray(), Rate);
            }

            if (last)
            {
                break;
            }
        }

        lock (Spoken)
        {
            Spoken.Add(([.. tokens], [.. hidden], voice));
        }
    }

    private async IAsyncEnumerable<AudioBuffer> SpeakAsync(ChatAnswerRows rows, string voice, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        int[] tokens = rows.Tokens[rows.PromptRows..];
        lock (Spoken)
        {
            Spoken.Add((tokens, rows.Hidden[(rows.PromptRows * rows.Width)..], voice));
            Rows.Add(rows);
        }

        foreach (int token in tokens)
        {
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            yield return new AudioBuffer(Enumerable.Repeat(token / 256f, 10).ToArray(), Rate);
        }
    }
}
