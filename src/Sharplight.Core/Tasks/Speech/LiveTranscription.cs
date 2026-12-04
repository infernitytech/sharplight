using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Channels;
using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// The default <see cref="ISpeechRecognizer.TranscribeLiveAsync"/>: live audio through a recognizer that only takes whole recordings. The input is read on its own
/// task (a slow pass never holds up the audio source); every <see cref="LiveTranscriptionOptions.UpdateInterval"/> of new audio one pass transcribes the pending
/// audio (everything after the last cut, <see cref="LiveTranscriptionState"/>) with <see cref="ISpeechRecognizer.TranscribeAsync"/>, and the state turns the
/// hypotheses into partial and final updates. When a pass takes longer than the interval, the next pass takes all audio received meanwhile.
/// </summary>
internal static class LiveTranscription
{
    // Confirmed text a pass is prompted with when ConditionOnPreviousText is set (the tail of it, as whisper_streaming does).
    private const int PromptCharacters = 200;

    /// <summary>Transcribes <paramref name="audio"/> live by re-decoding it with <paramref name="recognizer"/>.</summary>
    /// <param name="recognizer">Any recognizer.</param>
    /// <param name="audio">The audio, in order (any rate and channel count).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults.</param>
    /// <param name="cancellationToken">Stops between passes.</param>
    public static IAsyncEnumerable<SpeechRecognitionUpdate> ReDecodeAsync(ISpeechRecognizer recognizer, IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(recognizer);
        ArgumentNullException.ThrowIfNull(audio);
        return RunAsync(recognizer, audio, options ?? new SpeechRecognitionOptions(), cancellationToken);
    }

    /// <summary>
    /// Reads <paramref name="audio"/> into a channel of mono samples at <paramref name="sampleRate"/> on a task of its own. Each piece is converted straight
    /// into a buffer rented from <paramref name="pool"/> and handed over to the reader: <see cref="ReceiveAsync"/>
    /// returns it to the pool once appended. Pieces still queued when the reader stops are left to the collector.
    /// </summary>
    /// <param name="audio">The audio (each buffer is copied before the next is requested, so the source may reuse it).</param>
    /// <param name="sampleRate">The model's rate.</param>
    /// <param name="cancellationToken">Stops reading.</param>
    /// <param name="pool">The pool of the pieces, or <see langword="null"/> for <see cref="BufferPool.Shared"/>.</param>
    /// <returns>The channel (completed when the audio ends, with the source's exception if it fails) and the reading task.</returns>
    internal static (ChannelReader<PooledBuffer<float>> Reader, Task Reading) Read(IAsyncEnumerable<AudioBuffer> audio, int sampleRate, CancellationToken cancellationToken,
        BufferPool? pool = null)
    {
        var piecePool = pool ?? BufferPool.Shared;
        var channel = Channel.CreateUnbounded<PooledBuffer<float>>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
        var reading = Task.Run(async () =>
        {
            try
            {
                await foreach (var buffer in audio.WithCancellation(cancellationToken).ConfigureAwait(false))
                {
                    if (buffer.FrameCount > 0)
                    {
                        var piece = MonoPiece(buffer, sampleRate, piecePool);
                        if (!channel.Writer.TryWrite(piece))
                        {
                            piece.Dispose();
                        }
                    }
                }

                channel.Writer.TryComplete();
            }
            catch (Exception error)
            {
                channel.Writer.TryComplete(error);
            }
        }, CancellationToken.None);
        return (channel.Reader, reading);
    }

    /// <summary>Waits until at least <paramref name="samples"/> samples arrived after <paramref name="since"/> or the audio ended, appending what arrives.</summary>
    /// <param name="reader">The audio channel of <see cref="Read"/>.</param>
    /// <param name="append">Takes each received piece (a view valid during the call; the piece goes back to its pool afterwards).</param>
    /// <param name="received">The samples received so far (after the appends).</param>
    /// <param name="since">The sample count of the last step.</param>
    /// <param name="samples">The samples to wait for.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>Whether the audio is still running (<see langword="false"/>: it ended, everything is appended).</returns>
    internal static async ValueTask<bool> ReceiveAsync(ChannelReader<PooledBuffer<float>> reader, Action<ReadOnlySpan<float>> append, Func<long> received, long since,
        long samples, CancellationToken cancellationToken)
    {
        while (true)
        {
            while (reader.TryRead(out var piece))
            {
                using (piece)
                {
                    append(piece.Span);
                }
            }

            if (received() - since >= samples)
            {
                return true;
            }

            if (!await reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
            {
                return false;
            }
        }
    }

    /// <summary>
    /// <see cref="ReceiveAsync"/> for streams that keep
    /// each piece as an array of its own (one array copy per piece).
    /// </summary>
    /// <param name="reader">The audio channel of <see cref="Read"/>.</param>
    /// <param name="append">Takes each received piece (its own array).</param>
    /// <param name="received">The samples received so far (after the appends).</param>
    /// <param name="since">The sample count of the last step.</param>
    /// <param name="samples">The samples to wait for.</param>
    /// <param name="cancellationToken">Stops waiting.</param>
    /// <returns>Whether the audio is still running (<see langword="false"/>: it ended, everything is appended).</returns>
    internal static ValueTask<bool> WaitForAsync(ChannelReader<PooledBuffer<float>> reader, Action<float[]> append, Func<long> received, long since, long samples,
        CancellationToken cancellationToken)
        => ReceiveAsync(reader, piece => append(piece.ToArray()), received, since, samples, cancellationToken);

    // The mono samples of a piece at the model's rate in a rented buffer, as AudioBuffer.ConvertTo(rate, 1) computes them (average, then resample), without an
    // intermediate copy when one step suffices.
    private static PooledBuffer<float> MonoPiece(AudioBuffer buffer, int sampleRate, BufferPool pool)
    {
        if (buffer.Channels == 1)
        {
            return buffer.SampleRate == sampleRate
                ? pool.RentCopy(buffer.Samples.Span)
                : AudioResampler.Resample(buffer.Samples.Span, 1, buffer.SampleRate, sampleRate, pool);
        }

        using var mono = buffer.ToMono(pool);
        return mono.SampleRate == sampleRate
            ? pool.RentCopy(mono.Samples.Span)
            : AudioResampler.Resample(mono.Samples.Span, 1, mono.SampleRate, sampleRate, pool);
    }

    private static async IAsyncEnumerable<SpeechRecognitionUpdate> RunAsync(ISpeechRecognizer recognizer, IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var live = options.Live ?? new LiveTranscriptionOptions();
        int rate = recognizer.SampleRate;
        long interval = Math.Max(1, (long)(live.UpdateInterval.TotalSeconds * rate));
        var state = new LiveTranscriptionState(live, rate);
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var (reader, reading) = Read(audio, rate, stop.Token);
        try
        {
            long passed = 0;
            bool running = true;
            while (running)
            {
                running = await ReceiveAsync(reader, state.Append, () => state.Received, passed, interval, cancellationToken).ConfigureAwait(false);
                if (!running && passed > 0 && state.Received == passed)
                {
                    // Nothing new since the last pass: its hypothesis stands.
                    foreach (var update in state.Finish())
                    {
                        yield return update;
                    }

                    break;
                }

                passed = state.Received;
                int pendingSamples = state.PendingCount;
                if (pendingSamples == 0)
                {
                    continue;
                }

                // A pooled copy of the pending audio per pass (the state's buffer changes with the next append), returned once the pass is done.
                SpeechRecognitionResult transcription;
                using (var pending = AudioBuffer.CopyOf(state.PendingSamples, rate))
                {
                    transcription = await recognizer.TranscribeAsync(pending, PassOptions(options, state), cancellationToken).ConfigureAwait(false);
                }

                foreach (var update in state.Accept(transcription, pendingSamples, last: !running))
                {
                    yield return update;
                }
            }
        }
        finally
        {
            await stop.CancelAsync().ConfigureAwait(false);
            await reading.ConfigureAwait(false);
        }
    }

    // A pass needs segment times (to cut at segment ends); with ConditionOnPreviousText it is prompted with the confirmed text; a detected language is kept.
    private static SpeechRecognitionOptions PassOptions(SpeechRecognitionOptions options, LiveTranscriptionState state)
    {
        var pass = options with
        {
            Timestamps = options.Timestamps == TimestampGranularity.Word ? TimestampGranularity.Word : TimestampGranularity.Segment,
            Language = options.Language ?? state.Language,
        };
        if (options.ConditionOnPreviousText)
        {
            string confirmed = state.ConfirmedText;
            if (confirmed.Length > 0)
            {
                string tail = confirmed.Length > PromptCharacters ? confirmed[^PromptCharacters..] : confirmed;
                pass = pass with { Prompt = new StringBuilder(options.Prompt).Append(options.Prompt is null ? "" : " ").Append(tail.TrimStart()).ToString() };
            }
        }

        return pass;
    }
}
