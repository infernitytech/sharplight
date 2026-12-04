using Sharplight.Audio;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A spoken answer in the streaming mode (#1158, MiniCPM-o's <c>streaming_generate</c>): the voice reads the answer's rows in text chunks as they become final
/// (<see cref="ChatAnswerStream"/>) and speaks before the text is complete. The sink is driven by hand, step by step, as the engine calls it.
/// </summary>
public sealed class ChatSpokenAnswerStreamingTests
{
    private const int Width = 2;

    private static readonly TimeSpan s_wait = TimeSpan.FromSeconds(10);

    /// <summary>One engine step's rows: tokens from <paramref name="text"/>, each hidden row [token, position].</summary>
    private static void Step(IHiddenStateSink sink, int position, string text)
    {
        var tokens = text.Select(c => (int)c).ToArray();
        var hidden = new float[tokens.Length * Width];
        for (int i = 0; i < tokens.Length; i++)
        {
            hidden[i * Width] = tokens[i];
            hidden[i * Width + 1] = position + i;
        }

        sink.Rows(position, tokens, hidden);
    }

    private static string Text(IEnumerable<int> tokens) => new([.. tokens.Select(t => (char)t)]);

    private static async Task<List<AudioBuffer>> Take(IAsyncEnumerator<AudioBuffer> audio, int count)
    {
        var chunks = new List<AudioBuffer>();
        for (int i = 0; i < count; i++)
        {
            Assert.True(await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, TestContext.Current.CancellationToken));
            chunks.Add(audio.Current);
        }

        return chunks;
    }

    private static async Task<List<AudioBuffer>> Rest(IAsyncEnumerator<AudioBuffer> audio)
    {
        var chunks = new List<AudioBuffer>();
        while (await audio.MoveNextAsync().AsTask().WaitAsync(s_wait, TestContext.Current.CancellationToken))
        {
            chunks.Add(audio.Current);
        }

        return chunks;
    }

    [Fact]
    public async Task The_first_chunk_is_spoken_before_the_text_is_complete()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 3 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Step(sink, 0, "a");
        Step(sink, 1, "b");
        Step(sink, 2, "c");
        // The newest step's row (c) can still change; the step after it makes it final.
        Step(sink, 3, "d");
        var first = await Take(audio, 3);
        Assert.Equal("abc", Text(first.Select(c => (int)MathF.Round(c.Samples.Span[0] * 256))));
        Step(sink, 4, "e");
        sink.Complete(FinishReason.Stop, 5, null);
        var rest = await Rest(audio);
        Assert.Equal("de", Text(rest.Select(c => (int)MathF.Round(c.Samples.Span[0] * 256))));
        Assert.Equal([("abc", false), ("de", true)], voice.Chunks.Select(c => (Text(c.Tokens), c.Last)));
        var (tokens, hidden, _) = Assert.Single(voice.Spoken);
        Assert.Equal("abcde", Text(tokens));
        Assert.Equal([97f, 0f, 98f, 1f, 99f, 2f, 100f, 3f, 101f, 4f], hidden);
    }

    [Fact]
    public async Task Rows_a_rejected_draft_replaces_are_never_spoken()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 2 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Step(sink, 0, "axy");   // the pending token and two drafts
        Step(sink, 1, "bz");    // x was rejected: b replaces it, with a new draft
        Step(sink, 2, "c");     // z was rejected too
        Step(sink, 3, "d");
        Step(sink, 0, "abc");   // a replay after preemption recomputes final rows
        sink.Complete(FinishReason.Length, 4, null);
        var all = await Rest(audio);
        Assert.Equal("abcd", Text(all.Select(c => (int)MathF.Round(c.Samples.Span[0] * 256))));
        Assert.Equal([("ab", false), ("cd", true)], voice.Chunks.Select(c => (Text(c.Tokens), c.Last)));
        var (_, hidden, _) = Assert.Single(voice.Spoken);
        Assert.Equal([97f, 0f, 98f, 1f, 99f, 2f, 100f, 3f], hidden);
    }

    [Fact]
    public async Task An_answer_ending_on_a_chunk_boundary_ends_with_an_empty_last_chunk()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 2 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Step(sink, 0, "a");
        Step(sink, 1, "b");
        Step(sink, 2, "c");
        await Take(audio, 2);
        sink.Complete(FinishReason.Stop, 2, null);   // fed 2: the row at 2 was a draft the stop token's step rejected
        Assert.Empty(await Rest(audio));
        Assert.Equal([("ab", false), ("", true)], voice.Chunks.Select(c => (Text(c.Tokens), c.Last)));
    }

    [Fact]
    public async Task A_cancelled_generation_keeps_what_was_spoken_and_stops()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 2 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Step(sink, 0, "a");
        Step(sink, 1, "b");
        Step(sink, 2, "c");
        await Take(audio, 2);
        sink.Complete(FinishReason.Cancelled, 3, null);
        Assert.Empty(await Rest(audio));
        Assert.Equal([("ab", false)], voice.Chunks.Select(c => (Text(c.Tokens), c.Last)));
    }

    [Fact]
    public async Task A_failed_generation_ends_the_audio_with_its_failure()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 2 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        var sink = (IHiddenStateSink)answer;
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Step(sink, 0, "a");
        sink.Complete(FinishReason.Error, 1, new InvalidOperationException("device lost"));
        var e = await Assert.ThrowsAsync<InvalidOperationException>(() => Rest(audio));
        Assert.Equal("device lost", e.Message);
    }

    [Fact]
    public async Task An_answer_without_rows_ends_without_audio()
    {
        var voice = new FakeChatSpeechOutput { StreamingChunk = 2 };
        using var answer = await voice.BeginAnswerAsync(cancellationToken: TestContext.Current.CancellationToken);
        ((IHiddenStateSink)answer).Complete(FinishReason.Stop, 0, null);
        await using var audio = answer.ReadAudioAsync(TestContext.Current.CancellationToken).GetAsyncEnumerator(TestContext.Current.CancellationToken);
        Assert.Empty(await Rest(audio));
        Assert.Empty(voice.Chunks);
    }
}
