using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A chat model's own voice for tests (#1058): speaks each answer token as one 10-sample chunk at 16 kHz (value = token / 256) and records the tokens and hidden
/// states it got. Its template context sets <c>use_tts_template</c>.
/// </summary>
internal sealed class FakeChatSpeechOutput : IChatSpeechOutput
{
    public const int Rate = 16000;

    public string DefaultVoice => "default";

    public List<(int[] Tokens, float[] Hidden, string Voice)> Spoken { get; } = [];

    public ValueTask<IReadOnlyList<string>> GetVoicesAsync(CancellationToken cancellationToken = default) => new(["default", "warm"]);

    public ValueTask<ChatSpokenAnswer> BeginAnswerAsync(string? voice = null, CancellationToken cancellationToken = default)
    {
        voice ??= DefaultVoice;
        if (voice is not ("default" or "warm"))
        {
            throw new ArgumentException($"The model has no voice '{voice}'.", nameof(voice));
        }

        return new(new ChatSpokenAnswer(voice, Rate, new Dictionary<string, object?> { ["use_tts_template"] = true }, ["<|tts_eos|>"],
            (tokens, hidden, ct) => SpeakAsync(tokens, hidden, voice, ct)));
    }

    private async IAsyncEnumerable<AudioBuffer> SpeakAsync(int[] tokens, float[] hidden, string voice, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        lock (Spoken)
        {
            Spoken.Add((tokens, hidden, voice));
        }

        foreach (int token in tokens)
        {
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            yield return new AudioBuffer(Enumerable.Repeat(token / 256f, 10).ToArray(), Rate);
        }
    }
}
