namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// The rows of a spoken answer as they become final, for a voice that speaks while the text is generated (#1158, MiniCPM-o's streaming mode). The engine's
/// <see cref="IHiddenStateSink"/> rows can come again at a position (a replay after preemption, the token that replaces a rejected draft), so a row counts as final
/// only once a later step started after it: a step's rows begin at its pending token, which is accepted, and every row before that position stays. The rows of the
/// newest step become final with the next step, or when the request completes (its fed count). The reader takes them in chunks with <see cref="TryNext"/>.
/// </summary>
internal sealed class ChatAnswerStream
{
    private readonly Lock _gate = new();
    private int[] _tokens = new int[64];
    private float[] _hidden = [];
    private int _width;
    private int _count;
    private int _final;
    private int _read;
    private bool _complete;
    private bool _failed;
    private TaskCompletionSource _changed = new(TaskCreationOptions.RunContinuationsAsynchronously);

    /// <summary>
    /// The prompt's layout when the stream carries its rows ahead of the answer's (<see cref="ChatSpokenAnswer.IncludesPrompt"/>, #1194; positions then count
    /// from the prompt's first row), else <see cref="ChatAnswerPrompt.None"/>. Set before the first row.
    /// </summary>
    public ChatAnswerPrompt Prompt { get; set; } = ChatAnswerPrompt.None;

    /// <summary>The width of the hidden states (0 before the first row).</summary>
    public int Width
    {
        get
        {
            lock (_gate)
            {
                return _width;
            }
        }
    }

    /// <summary>The tokens whose rows arrived so far, in order (a copy).</summary>
    public int[] Tokens
    {
        get
        {
            lock (_gate)
            {
                return _tokens[.._count];
            }
        }
    }

    /// <summary>Records rows of one step (<see cref="IHiddenStateSink.Rows"/>); called on the engine's scheduler thread, so it only copies.</summary>
    /// <param name="position">The position of the first row among the generated tokens.</param>
    /// <param name="tokens">The fed tokens.</param>
    /// <param name="hidden">Their hidden states [tokens, width].</param>
    public void Rows(int position, ReadOnlySpan<int> tokens, ReadOnlySpan<float> hidden)
    {
        if (tokens.Length == 0)
        {
            return;
        }

        TaskCompletionSource? signal = null;
        lock (_gate)
        {
            if (_complete)
            {
                return;
            }

            if (_width == 0)
            {
                _width = hidden.Length / tokens.Length;
            }

            int end = position + tokens.Length;
            if (end > _tokens.Length)
            {
                Array.Resize(ref _tokens, Math.Max(end, 2 * _tokens.Length));
            }

            if ((long)end * _width > _hidden.Length)
            {
                Array.Resize(ref _hidden, (int)Math.Max((long)end * _width, 2L * _hidden.Length));
            }

            // Rows the reader already took are final; a replay of them carries the same tokens and is not copied again.
            int from = Math.Max(position, _read);
            if (from < end)
            {
                tokens[(from - position)..].CopyTo(_tokens.AsSpan(from));
                hidden.Slice((from - position) * _width, (end - from) * _width).CopyTo(_hidden.AsSpan(from * _width));
            }

            if (position <= _count)
            {
                // A gap (never expected: rows come in order) would speak zeros; the contiguous prefix only.
                _count = Math.Max(_count, end);
            }

            int final = Math.Min(position, _count);
            if (final > _final)
            {
                _final = final;
                signal = Swap();
            }
        }

        signal?.TrySetResult();
    }

    /// <summary>The request finished (<see cref="IHiddenStateSink.Complete"/>).</summary>
    /// <param name="fed">How many generated tokens were fed (the final rows); ignored when <paramref name="speak"/> is false.</param>
    /// <param name="speak">Whether the answer is spoken to its end (a stop or a length end); false for a failed or cancelled request, which ends the reader.</param>
    public void Complete(int fed, bool speak)
    {
        TaskCompletionSource signal;
        lock (_gate)
        {
            if (_complete)
            {
                return;
            }

            _complete = true;
            _failed = !speak;
            _count = Math.Clamp(fed, _read, _count);
            _final = _count;
            signal = Swap();
        }

        signal.TrySetResult();
    }

    /// <summary>
    /// Waits for the next chunk: <paramref name="rows"/> final rows; once the request completed, the remaining ones in chunks of at most <paramref name="rows"/>,
    /// the last one marked (an empty last chunk when nothing remains).
    /// Returns <see langword="false"/> after the last chunk, or when the request failed or was cancelled.
    /// </summary>
    /// <param name="rows">The chunk's rows (before the end).</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <param name="tokens">The chunk's tokens.</param>
    /// <param name="hidden">Their hidden states [tokens, <see cref="Width"/>].</param>
    /// <param name="last">Whether it is the answer's last chunk.</param>
    public bool TryNext(int rows, CancellationToken cancellationToken, out int[] tokens, out float[] hidden, out bool last)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(rows, 1);
        while (true)
        {
            Task changed;
            lock (_gate)
            {
                if (_failed || _read < 0)
                {
                    break;
                }

                if (_complete || _final - _read >= rows)
                {
                    int take = Math.Min(rows, _final - _read);
                    last = _complete && take == _final - _read;
                    tokens = _tokens[_read..(_read + take)];
                    hidden = _hidden[(_read * _width)..((_read + take) * _width)];
                    _read = last ? -1 : _read + take;
                    return true;
                }

                changed = _changed.Task;
            }

            changed.Wait(cancellationToken);
        }

        tokens = [];
        hidden = [];
        last = false;
        return false;
    }

    private TaskCompletionSource Swap()
    {
        var signal = _changed;
        _changed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        return signal;
    }
}
