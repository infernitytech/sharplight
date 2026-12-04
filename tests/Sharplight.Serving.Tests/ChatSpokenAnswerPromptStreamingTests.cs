using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A streaming spoken answer whose voice reads the prompt's rows too (#1194, Qwen2.5-Omni's talker following the thinker): the stream carries the prompt's rows
/// ahead of the answer's (positions from the prompt's first row), its <see cref="ChatAnswerStream.Prompt"/> is the request's layout, and the end counts the
/// prompt's rows plus the fed answer tokens. The sink is driven by hand, step by step, as the engine calls it.
/// </summary>
public sealed class ChatSpokenAnswerPromptStreamingTests
{
    private const int Width = 2;

    private static readonly TimeSpan s_wait = TimeSpan.FromSeconds(10);

    private static void Step(IHiddenStateSink sink, int position, params int[] tokens)
    {
        var hidden = new float[tokens.Length * Width];
        for (int i = 0; i < tokens.Length; i++)
        {
            hidden[i * Width] = tokens[i];
            hidden[i * Width + 1] = position + i;
        }

        sink.Rows(position, tokens, hidden);
    }

    [Fact]
    public async Task The_voice_starts_with_the_prompt_and_the_first_answer_row_and_reads_the_rest_as_it_comes()
    {
        var ct = TestContext.Current.CancellationToken;
        var first = new TaskCompletionSource<(int[] Tokens, ChatAnswerPrompt Prompt)>(TaskCreationOptions.RunContinuationsAsynchronously);
        var rest = new List<(int Token, bool Last)>();
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var answer = new ChatSpokenAnswer("v", 16000, new Dictionary<string, object?>(), [], (ChatAnswerStream stream, CancellationToken token) =>
        {
            var rows = Task.Run(() =>
            {
                Assert.True(stream.TryNext(stream.Prompt.Rows + 1, token, out var tokens, out _, out bool last));
                Assert.False(last);
                first.TrySetResult((tokens, stream.Prompt));
                while (!last && stream.TryNext(1, token, out var next, out _, out last))
                {
                    rest.AddRange(next.Select(t => (t, last)));
                }

                done.TrySetResult();
            }, CancellationToken.None);
            return Speak(rows);
        }, includesPrompt: true, systemPrompt: "speak");
        Assert.True(answer.Streams);
        Assert.True(answer.IncludesPrompt);
        Assert.Equal("speak", answer.SystemPrompt);
        answer.SetPrompt(new GenerationRequest { PromptTokens = new[] { 1, 2, 3 } });
        var sink = (IHiddenStateSink)answer;
        Assert.True(sink.IncludesPrompt);
        await using var audio = answer.ReadAudioAsync(ct).GetAsyncEnumerator(ct);

        // The prompt in two prefill chunks, then the decode steps: the first answer row (position 3) is final once the step at 4 started.
        Step(sink, 0, 1, 2);
        Step(sink, 2, 3, 10);
        Assert.False(first.Task.IsCompleted);
        Step(sink, 4, 11);
        var (head, prompt) = await first.Task.WaitAsync(s_wait, ct);
        Assert.Equal([1, 2, 3, 10], head);
        Assert.Equal(3, prompt.Rows);
        Assert.Equal([0, 1, 2], prompt.Positions);
        Assert.Equal(3, prompt.NextPosition);
        Step(sink, 5, 12);
        sink.Complete(FinishReason.Stop, 3, null);   // fed 10, 11, 12 (the stop token sampled after 12 is never fed)
        await done.Task.WaitAsync(s_wait, ct);
        Assert.Equal([(11, false), (12, true)], rest);
        Assert.True(await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, ct));
        Assert.False(await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, ct));
    }

    [Fact]
    public async Task A_failed_generation_releases_a_voice_waiting_for_the_first_answer_row()
    {
        var ct = TestContext.Current.CancellationToken;
        var released = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var answer = new ChatSpokenAnswer("v", 16000, new Dictionary<string, object?>(), [], (ChatAnswerStream stream, CancellationToken token) =>
        {
            var rows = Task.Run(() => released.TrySetResult(stream.TryNext(stream.Prompt.Rows + 1, CancellationToken.None, out _, out _, out _)), CancellationToken.None);
            return Speak(rows);
        }, includesPrompt: true);
        answer.SetPrompt(new GenerationRequest { PromptTokens = new[] { 1, 2, 3 } });
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(ct).GetAsyncEnumerator(ct);
        Step(sink, 0, 1, 2, 3);
        var failure = new InvalidOperationException("device lost");
        sink.Complete(FinishReason.Error, 0, failure);
        Assert.False(await released.Task.WaitAsync(s_wait, ct));
        Assert.Same(failure, await Assert.ThrowsAsync<InvalidOperationException>(async () => await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, ct)));
    }

    private static async IAsyncEnumerable<AudioBuffer> Speak(Task rows)
    {
        await rows.ConfigureAwait(false);
        yield return new AudioBuffer(new float[] { 0.5f }, 16000);
    }
}
