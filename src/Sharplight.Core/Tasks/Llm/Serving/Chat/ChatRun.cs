using System.Text;
using System.Threading.Channels;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>A submitted chat/completion request: stream <see cref="ChatEvent"/>s or wait for the <see cref="ChatResult"/>.</summary>
public sealed class ChatRun
{
    private readonly IReadOnlyList<GenerationHandle> _handles;
    private readonly Func<ChatOutputParser>? _parserFactory;

    internal ChatRun(IReadOnlyList<GenerationHandle> handles, Func<ChatOutputParser>? parserFactory, int promptTokens)
    {
        _handles = handles;
        _parserFactory = parserFactory;
        PromptTokens = promptTokens;
    }

    /// <summary>Length of the rendered prompt.</summary>
    public int PromptTokens { get; }
    /// <summary>Number of choices (the request's <c>N</c>).</summary>
    public int ChoiceCount => _handles.Count;

    /// <summary>Cancels all choices; their streams end with <see cref="FinishReason.Cancelled"/>.</summary>
    public void Cancel()
    {
        foreach (var h in _handles)
        {
            h.Cancel();
        }
    }

    /// <summary>Streams events of all choices (interleaved when N &gt; 1). Abandoning the enumeration cancels the requests.</summary>
    public async IAsyncEnumerable<ChatEvent> ReadAllAsync([System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (_handles.Count == 1)
        {
            await foreach (var e in Choice(0, cancellationToken).ConfigureAwait(false))
            {
                yield return e;
            }

            yield break;
        }
        var ch = Channel.CreateUnbounded<ChatEvent>(new UnboundedChannelOptions { SingleReader = true });
        var tasks = Enumerable.Range(0, _handles.Count).Select(i => Task.Run(async () =>
        {
            await foreach (var e in Choice(i, cancellationToken).ConfigureAwait(false))
            {
                ch.Writer.TryWrite(e);
            }
        }, CancellationToken.None)).ToArray();
        _ = Task.WhenAll(tasks).ContinueWith(t => ch.Writer.TryComplete(t.Exception?.GetBaseException()), TaskScheduler.Default);
        try
        {
            await foreach (var e in ch.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                yield return e;
            }
        }
        finally
        {
            Cancel();
        }
    }

    private async IAsyncEnumerable<ChatEvent> Choice(int index, [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var parser = _parserFactory?.Invoke();
        var reasoning = new ReasoningTokenCounter();
        await foreach (var c in _handles[index].ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            bool reasoningBefore = parser?.InReasoning == true;
            if (c.Text.Length > 0)
            {
                if (parser is null)
                {
                    yield return new ChatEvent(index, Text: c.Text);
                }
                else
                {
                    foreach (var e in Map(index, parser.Push(c.Text)))
                    {
                        yield return e;
                    }
                }
            }
            if (c.Logprobs is not null)
            {
                yield return new ChatEvent(index, Logprobs: c.Logprobs);
            }

            if (c.Finish is { } f)
            {
                if (parser is not null)
                {
                    foreach (var e in Map(index, parser.Complete()))
                    {
                        yield return e;
                    }
                }

                reasoning.Add(c, reasoningBefore || parser?.InReasoning == true);
                var reason = f switch
                {
                    FinishReason.Stop when parser?.ToolCallCount > 0 => FinishReason.ToolCalls,
                    _ => f,
                };
                var usage = c.Usage is { } u ? u with { ReasoningTokens = reasoning.Total(u.CompletionTokens) } : (GenerationUsage?)null;
                yield return new ChatEvent(index, Finish: reason, Usage: usage, StopSequence: c.StopSequence, Failure: c.Failure, Timings: c.Timings);
            }
            else
            {
                // A token belongs to the reasoning block when the parser was inside it before or after the token's text: that counts the
                // start and end markers too (before = content / after = reasoning, and the other way round).
                reasoning.Add(c, reasoningBefore || parser?.InReasoning == true);
            }
        }
    }

    private static IEnumerable<ChatEvent> Map(int index, IReadOnlyList<ChatOutputPiece> pieces)
    {
        foreach (var p in pieces)
        {
            yield return p.Kind switch
            {
                ChatOutputPieceKind.Content => new ChatEvent(index, Text: p.Text),
                ChatOutputPieceKind.Reasoning => new ChatEvent(index, Reasoning: p.Text),
                _ => new ChatEvent(index, ToolCall: p.Call),
            };
        }
    }

    /// <summary>Waits for all choices and returns them with their usage.</summary>
    public async Task<ChatResult> CompleteAsync(CancellationToken cancellationToken = default)
    {
        int n = _handles.Count;
        var content = Enumerable.Range(0, n).Select(_ => new StringBuilder()).ToArray();
        var reasoning = Enumerable.Range(0, n).Select(_ => new StringBuilder()).ToArray();
        var calls = Enumerable.Range(0, n).Select(_ => new List<ToolCall>()).ToArray();
        var lps = Enumerable.Range(0, n).Select(_ => new List<TokenLogprob>()).ToArray();
        var choices = new ChatChoice?[n];
        await foreach (var e in ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            int i = e.Index;
            if (e.Text is not null)
            {
                content[i].Append(e.Text);
            }

            if (e.Reasoning is not null)
            {
                reasoning[i].Append(e.Reasoning);
            }

            if (e.ToolCall is not null)
            {
                calls[i].Add(e.ToolCall);
            }

            if (e.Logprobs is not null)
            {
                lps[i].AddRange(e.Logprobs);
            }

            if (e.Finish is { } f)
            {
                choices[i] = new ChatChoice
                {
                    Index = i, Text = content[i].ToString(), Reasoning = reasoning[i].Length > 0 ? reasoning[i].ToString() : null,
                    ToolCalls = calls[i], Finish = f, StopSequence = e.StopSequence, Failure = e.Failure, Logprobs = lps[i], Usage = e.Usage ?? default,
                    Timings = e.Timings,
                };
            }
        }
        var done = choices.Select(c => c ?? throw new InvalidOperationException("A choice ended without a finish event.")).ToList();
        return new ChatResult
        {
            Choices = done,
            Usage = new GenerationUsage(done[0].Usage.PromptTokens, done.Sum(c => c.Usage.CompletionTokens), done[0].Usage.CachedTokens)
            {
                ReasoningTokens = done.Sum(c => c.Usage.ReasoningTokens),
            },
        };
    }
}
