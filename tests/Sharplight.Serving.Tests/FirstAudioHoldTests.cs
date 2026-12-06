using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The hold for a spoken answer's first audio (#1424): while a voice that speaks during the text's generation works on its first audio, the language model's
/// steps on the same device would slow it down, so engines skip their steps while every running request holds (<see cref="IHiddenStateSink.HoldsGeneration"/>; the batching
/// engine's step tests are in Sharplight Server).
/// </summary>
public sealed class FirstAudioHoldTests
{
    private static readonly TimeSpan s_wait = TimeSpan.FromSeconds(10);

    private static async Task Until(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow + s_wait;
        while (!condition())
        {
            Assert.True(DateTime.UtcNow < deadline, "the condition did not come true");
            await Task.Delay(2, TestContext.Current.CancellationToken);
        }
    }

    private static void Rows(IHiddenStateSink sink, int position, string text)
        => sink.Rows(position, text.Select(c => (int)c).ToArray(), new float[text.Length]);

    private static void Rows(ChatAnswerStream stream, int position, string text)
        => stream.Rows(position, text.Select(c => (int)c).ToArray(), new float[text.Length]);

    /// <summary>
    /// The hold is a typed option (#1969): the answer's own <see cref="ChatSpokenAnswer.FirstAudioHold"/>, else the serving model's
    /// <see cref="ModelServiceOptions.SpokenFirstAudioHold"/>, else 1 s.
    /// </summary>
    [Fact]
    public void The_hold_is_the_answers_else_the_models_else_one_second()
    {
        using var answer = new Speaker().Answer(null);
        Assert.Equal(TimeSpan.FromSeconds(1), answer.FirstAudioHoldInEffect);
        answer.ServiceFirstAudioHold = TimeSpan.FromMilliseconds(300);
        Assert.Equal(TimeSpan.FromMilliseconds(300), answer.FirstAudioHoldInEffect);
        answer.FirstAudioHold = TimeSpan.Zero;
        Assert.Equal(TimeSpan.Zero, answer.FirstAudioHoldInEffect);
    }

    [Fact]
    public async Task The_stream_holds_while_its_reader_works_on_a_chunk_or_asked_for_the_hold()
    {
        var stream = new ChatAnswerStream();
        Assert.False(stream.Holds(out _));
        Rows(stream, 0, "ab");
        Rows(stream, 2, "c");   // makes a and b final
        Assert.False(stream.Holds(out _));   // the reader has taken nothing yet
        Assert.True(stream.TryNext(2, TestContext.Current.CancellationToken, out var first, out _, out _));
        Assert.Equal("ab", new string([.. first.Select(t => (char)t)]));
        Assert.True(stream.Holds(out long since));
        Assert.NotEqual(0, since);

        // Waiting for rows that are not final yet: the text is needed, no hold.
        var next = Task.Run(() => stream.TryNext(2, TestContext.Current.CancellationToken, out _, out _, out _), TestContext.Current.CancellationToken);
        await Until(() => !stream.Holds(out _));
        // The reader has what its first audio needs: held while it waits too.
        stream.HoldGeneration();
        Assert.True(stream.Holds(out _));
        Rows(stream, 3, "d");
        Rows(stream, 4, "e");
        Assert.True(await next.WaitAsync(s_wait, TestContext.Current.CancellationToken));
        Assert.True(stream.Holds(out _));
        stream.Complete(5, speak: true);
        Assert.False(stream.Holds(out _));
    }

    [Fact]
    public async Task A_spoken_answer_holds_until_its_first_audio_is_out()
    {
        var speaker = new Speaker();
        using var answer = speaker.Answer(TimeSpan.FromSeconds(30));
        var sink = (IHiddenStateSink)answer;
        Assert.False(sink.HoldsGeneration);
        Rows(sink, 0, "ab");
        Rows(sink, 2, "c");
        await speaker.TookFirst.Task.WaitAsync(s_wait, TestContext.Current.CancellationToken);
        Assert.True(sink.HoldsGeneration);
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        speaker.Speak.SetResult();
        Assert.True(await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, TestContext.Current.CancellationToken));
        Assert.False(sink.HoldsGeneration);
        sink.Complete(FinishReason.Stop, 3, null);
    }

    [Fact]
    public async Task The_hold_ends_after_its_limit_and_a_zero_limit_never_holds()
    {
        foreach (var limit in new[] { TimeSpan.FromMilliseconds(100), TimeSpan.Zero })
        {
            var speaker = new Speaker();
            using var answer = speaker.Answer(limit);
            var sink = (IHiddenStateSink)answer;
            Rows(sink, 0, "ab");
            Rows(sink, 2, "c");
            await speaker.TookFirst.Task.WaitAsync(s_wait, TestContext.Current.CancellationToken);
            if (limit > TimeSpan.Zero)
            {
                Assert.True(sink.HoldsGeneration);
                await Until(() => !sink.HoldsGeneration);
            }
            else
            {
                Assert.False(sink.HoldsGeneration);
            }

            sink.Complete(FinishReason.Stop, 3, null);
            speaker.Speak.SetResult();
        }
    }

    /// <summary>A streaming voice that takes its first text chunk (two rows), asks for the hold and speaks one chunk once <see cref="Speak"/> is set.</summary>
    private sealed class Speaker
    {
        public TaskCompletionSource TookFirst { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public TaskCompletionSource Speak { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public ChatSpokenAnswer Answer(TimeSpan? hold)
            => new("default", 16000, new Dictionary<string, object?>(), [], (stream, ct) => SpeakAsync(stream, ct)) { FirstAudioHold = hold };

        private async IAsyncEnumerable<AudioBuffer> SpeakAsync(ChatAnswerStream stream, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.Yield();
            if (!stream.TryNext(2, cancellationToken, out _, out _, out _))
            {
                yield break;
            }

            stream.HoldGeneration();
            TookFirst.TrySetResult();
            await Speak.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
            yield return new AudioBuffer(new float[10], 16000);
        }
    }
}
