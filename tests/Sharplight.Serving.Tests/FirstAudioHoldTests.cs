using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// The hold for a spoken answer's first audio (#1424): while a voice that speaks during the text's generation works on its first audio, the language model's
/// steps on the same device would slow it down, so the engine skips its steps while every running request holds (<see cref="IHiddenStateSink.HoldsGeneration"/>).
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

    [Fact]
    public async Task The_engine_skips_steps_while_every_running_request_holds()
    {
        var d = new FakeBatchDecoder(2) { HiddenSize = 4 };
        d.Script("abcdefghij");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var sink = new HoldingSink(holdAfterRows: 3);
        var held = e.Submit(new GenerationRequest { PromptTokens = T.Prompt("hi"), MaxTokens = 8, Sampling = SamplingOptions.Greedy, HiddenStates = sink },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        await Until(() => sink.Hold);
        await Task.Delay(50, TestContext.Current.CancellationToken);   // a step that was already running when the hold began
        int steps = d.Steps.Count;
        await Task.Delay(150, TestContext.Current.CancellationToken);
        Assert.Equal(steps, d.Steps.Count);
        Assert.False(held.IsCompleted);

        // Another request is not held: the engine steps again (the held request too).
        var other = await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("x"), MaxTokens = 3, Sampling = SamplingOptions.Greedy },
            TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken).WaitAsync(s_wait, TestContext.Current.CancellationToken);
        Assert.Equal("abc", other.Text);

        sink.Hold = false;
        var result = await held.WaitAsync(s_wait, TestContext.Current.CancellationToken);
        Assert.Equal("abcdefgh", result.Text);
        Assert.Equal(FinishReason.Length, sink.End);
    }

    [Fact]
    public async Task Beside_another_request_the_engine_yields_a_share_of_each_step_while_one_holds()
    {
        var ct = TestContext.Current.CancellationToken;
        var d = new FakeBatchDecoder(2) { HiddenSize = 4, StepDelay = TimeSpan.FromMilliseconds(15) };
        d.Script("abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz");
        using var e = new InferenceEngine(d, new FakeTokenizer());
        var sink = new HoldingSink(holdAfterRows: 3);
        var held = e.Submit(new GenerationRequest { PromptTokens = T.Prompt("hi"), MaxTokens = 48, Sampling = SamplingOptions.Greedy, HiddenStates = sink }, ct)
            .CompleteAsync(ct);
        await Until(() => sink.Hold);

        // Held beside another request: the engine steps (the other text is never held), then waits 0.7 / 0.3 of the step (#1495).
        var clock = System.Diagnostics.Stopwatch.StartNew();
        var other = await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("x"), MaxTokens = 10, Sampling = SamplingOptions.Greedy }, ct)
            .CompleteAsync(ct).WaitAsync(s_wait, ct);
        var shared = clock.Elapsed;
        Assert.Equal("abcdefghij", other.Text);
        Assert.False(held.IsCompleted);

        // No hold: back to back.
        sink.Hold = false;
        clock.Restart();
        other = await e.Submit(new GenerationRequest { PromptTokens = T.Prompt("y"), MaxTokens = 10, Sampling = SamplingOptions.Greedy }, ct)
            .CompleteAsync(ct).WaitAsync(s_wait, ct);
        var free = clock.Elapsed;
        Assert.Equal("abcdefghij", other.Text);
        Assert.True(shared > 1.8 * free, $"held beside another request {shared.TotalMilliseconds:F0} ms, without a hold {free.TotalMilliseconds:F0} ms");

        await held.WaitAsync(s_wait, ct);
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

        public ChatSpokenAnswer Answer(TimeSpan hold)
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

    /// <summary>A sink that holds the generation once it got <c>holdAfterRows</c> rows, until the test clears <see cref="Hold"/>.</summary>
    private sealed class HoldingSink(int holdAfterRows) : IHiddenStateSink
    {
        private int _rows;
        private bool _armed = true;
        private volatile bool _hold;

        public bool Hold
        {
            get => _hold;
            set => _hold = value;
        }

        public FinishReason? End { get; private set; }

        public bool HoldsGeneration => _hold;

        public void Rows(int position, ReadOnlySpan<int> tokens, ReadOnlySpan<float> hidden)
        {
            _rows += tokens.Length;
            if (_armed && _rows >= holdAfterRows)
            {
                _armed = false;
                _hold = true;
            }
        }

        public void Complete(FinishReason reason, int fed, Exception? failure) => End = reason;
    }
}
