using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Speech;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat model's own voice for tests (#1058): speaks each answer token as one 10-sample chunk at 16 kHz (value = token / 256) and records the tokens and hidden
/// states it got. Its template context sets <c>use_tts_template</c>. With <see cref="IncludesPrompt"/> (Qwen2.5-Omni's talker, #1029) it also gets the prompt's rows
/// and asks for a system prompt; <see cref="Rows"/> keeps what it got. With <see cref="StreamingChunk"/> it speaks while the text is generated (#1158): it reads
/// the answer's final rows in chunks of that many tokens and records each chunk in <see cref="Chunks"/> (the whole answer still goes to <see cref="Spoken"/>).
/// It takes voices from recordings (#1222) as voices of <see cref="Family"/>: saved in the caller's library, else kept in memory; an answer in a saved voice
/// records the library it came from in <see cref="Answers"/>.
/// </summary>
internal sealed class FakeChatSpeechOutput : IChatSpeechOutput
{
    public const int Rate = 16000;

    /// <summary>The architecture of the voices it takes.</summary>
    public const string Family = "fake-chat-voice";

    private static readonly string[] s_builtIn = ["default", "warm"];
    private readonly List<string> _taken = [];

    public string DefaultVoice => "default";

    public int SampleRate => Rate;

    public List<(int[] Tokens, float[] Hidden, string Voice)> Spoken { get; } = [];

    public List<ChatAnswerRows> Rows { get; } = [];

    public bool IncludesPrompt { get; init; }

    /// <summary>The voice's own chat template (MiniCPM-o 2.6's TTS template, #1162), or null for the model's.</summary>
    public string? Template { get; init; }

    /// <summary>The text chunk size of the streaming mode, or 0 to speak after the whole text.</summary>
    public int StreamingChunk { get; init; }

    /// <summary>The chunks the streaming mode read: tokens and whether the chunk was the last.</summary>
    public List<(int[] Tokens, bool Last)> Chunks { get; } = [];

    /// <summary>Every answer begun: its voice and the root of the library its saved voice came from (null for a built-in or in-memory voice).</summary>
    public List<(string Voice, string? Library)> Answers { get; } = [];

    public string? VoiceArchitecture => Family;

    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        lock (_taken)
        {
            return new([.. s_builtIn, .. library?.List(Family) ?? [.. _taken]]);
        }
    }

    public Task<VoiceProfile> CreateVoiceAsync(string name, AudioBuffer recording, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        if (s_builtIn.Contains(name))
        {
            throw new ArgumentException($"'{name}' is a built-in voice.", nameof(name));
        }

        var profile = new VoiceProfile
        {
            Name = name,
            Architecture = Family,
            SampleRate = recording.SampleRate,
            Tensors = new Dictionary<string, VoiceTensor> { ["mean"] = VoiceTensor.From(new float[] { recording.Samples.Length }) },
        };
        if (library is not null)
        {
            library.Save(profile);
        }
        else
        {
            lock (_taken)
            {
                _taken.Add(name);
            }
        }

        return Task.FromResult(profile);
    }

    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, VoiceLibrary? library = null, CancellationToken cancellationToken = default)
    {
        voice ??= DefaultVoice;
        string? source = null;
        if (!s_builtIn.Contains(voice))
        {
            bool known;
            lock (_taken)
            {
                known = library is null ? _taken.Contains(voice) : library.ArchitectureOf(voice) == Family;
            }

            if (!known)
            {
                throw new ArgumentException($"The model has no voice '{voice}'.", nameof(voice));
            }

            source = library?.Root;
        }

        lock (Answers)
        {
            Answers.Add((voice, source));
        }

        var context = new Dictionary<string, object?> { ["use_tts_template"] = true };
        var template = Template is null ? null : new Templating.ChatTemplate(Template, null, null);
        return new(StreamingChunk > 0
            ? new ChatSpokenAnswer(voice, Rate, context, ["<|tts_eos|>"], (stream, ct) => SpeakStreamingAsync(stream, voice, ct)) { Template = template }
            : new ChatSpokenAnswer(voice, Rate, context, ["<|tts_eos|>"], (rows, ct) => SpeakAsync(rows, voice, ct), IncludesPrompt, IncludesPrompt ? "Speak." : null) { Template = template });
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
