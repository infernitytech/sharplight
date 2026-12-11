using System.Runtime.CompilerServices;
using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>
/// The language of a live transcription without one (#2876): the audio is held back until <see cref="LiveTranscriptionOptions.LanguageIdentificationWindow"/>
/// of speech arrived after its onset (or the audio ended), the identifier names the language from that stretch, and the inner live transcription starts with
/// it and gets the held-back audio first, then the rest as it arrives. The language stays fixed for the stream.
/// </summary>
/// <remarks>
/// The onset is the first 20 ms frame whose RMS reaches <see cref="OnsetLevel"/> (-40 dBFS). Audio before the onset is held back up to
/// <see cref="MaxLeadingAudio"/>; older leading audio (a muted microphone, a long silence) is dropped and the updates' times are shifted by its length, so they
/// still count from the stream's first sample and the memory stays bounded.
/// </remarks>
internal static class LiveLanguageIdentification
{
    /// <summary>The RMS level of a 20 ms frame that counts as the onset of speech (-40 dBFS).</summary>
    internal const float OnsetLevel = 0.01f;

    /// <summary>The audio before the onset that the identifier hears too (the attack of the first word).</summary>
    internal static readonly TimeSpan LeadIn = TimeSpan.FromMilliseconds(250);

    /// <summary>The longest stretch of audio before the onset that is held back; older audio is dropped.</summary>
    internal static readonly TimeSpan MaxLeadingAudio = TimeSpan.FromSeconds(10);

    /// <summary>Runs <paramref name="inner"/>'s live transcription with the language <paramref name="identifier"/> names from the stream's first speech.</summary>
    /// <param name="inner">The recognizer that needs a language.</param>
    /// <param name="identifier">The identifier.</param>
    /// <param name="audio">The live audio.</param>
    /// <param name="options">The request (without a language).</param>
    /// <param name="cancellationToken">Stops waiting, identification and transcription.</param>
    public static async IAsyncEnumerable<SpeechRecognitionUpdate> TranscribeAsync(ISpeechRecognizer inner, ISpokenLanguageIdentifier identifier,
        IAsyncEnumerable<AudioBuffer> audio, SpeechRecognitionOptions? options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var window = options?.Live?.LanguageIdentificationWindow ?? new LiveTranscriptionOptions().LanguageIdentificationWindow;
        var source = audio.GetAsyncEnumerator(cancellationToken);
        bool handedOver = false;
        try
        {
            var held = new HeldAudio(identifier.SampleRate);
            bool more = true;
            while (!held.HasSpeech(window) && (more = await source.MoveNextAsync().ConfigureAwait(false)))
            {
                held.Add(source.Current);
            }

            if (held.Pieces.Count == 0)
            {
                yield break;
            }

            using var analyzed = new AudioBuffer(held.IdentificationSamples(), identifier.SampleRate);
            var identified = await identifier.IdentifyAsync(analyzed, new SpokenLanguageIdentificationOptions { Candidates = inner.SupportedLanguages, TopK = 1 },
                cancellationToken).ConfigureAwait(false);
            var resolved = (options ?? new SpeechRecognitionOptions()) with { Language = identified.Language };
            var offset = held.Dropped;

            // The replay reads the rest of the source on the inner transcription's reader and disposes it there (never concurrently with a read).
            handedOver = more;
            await foreach (var update in inner.TranscribeLiveAsync(Replay(held.Pieces, more ? source : null), resolved, cancellationToken).ConfigureAwait(false))
            {
                yield return offset == TimeSpan.Zero ? update : Shift(update, offset);
            }
        }
        finally
        {
            if (!handedOver)
            {
                await source.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    // The held-back pieces, then the rest of the source (null: it ended), which it disposes when the reader stops.
    private static async IAsyncEnumerable<AudioBuffer> Replay(List<AudioBuffer> held, IAsyncEnumerator<AudioBuffer>? rest)
    {
        try
        {
            foreach (var piece in held)
            {
                yield return piece;
            }

            held.Clear();
            while (rest is not null && await rest.MoveNextAsync().ConfigureAwait(false))
            {
                yield return rest.Current;
            }
        }
        finally
        {
            if (rest is not null)
            {
                await rest.DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    // The update with its times counted from the stream's first sample instead of the first one the inner transcription got.
    private static SpeechRecognitionUpdate Shift(SpeechRecognitionUpdate update, TimeSpan offset) => update with
    {
        Start = update.Start + offset,
        End = update.End + offset,
        Received = update.Received + offset,
        Words = update.Words.Select(w => w with { Start = w.Start + offset, End = w.End + offset }).ToList(),
    };

    // The audio held back so far: copies of the received pieces (the caller may reuse its buffers) and their mono samples at the identifier's rate.
    private sealed class HeldAudio(int rate)
    {
        private readonly int _frame = Math.Max(1, rate / 50);
        private readonly List<float[]> _mono = [];
        private long _monoSamples;      // samples in _mono
        private long _scanned;          // samples of _mono checked for the onset
        private long _onset = -1;       // sample of _mono where the speech starts, -1 before it

        /// <summary>Copies of the held-back pieces, in order.</summary>
        public List<AudioBuffer> Pieces { get; } = [];

        /// <summary>The length of the leading audio dropped (<see cref="MaxLeadingAudio"/>).</summary>
        public TimeSpan Dropped { get; private set; }

        public void Add(AudioBuffer piece)
        {
            if (piece.FrameCount == 0)
            {
                return;
            }

            Pieces.Add(piece.Detach());
            using var mono = piece.ConvertTo(rate, 1);
            _mono.Add(mono.Samples.ToArray());
            _monoSamples += mono.FrameCount;
            FindOnset();
            if (_onset < 0)
            {
                DropLeadingAudio();
            }
        }

        /// <summary>Whether at least <paramref name="window"/> arrived after the onset.</summary>
        public bool HasSpeech(TimeSpan window) => _onset >= 0 && _monoSamples - _onset >= (long)(window.TotalSeconds * rate);

        /// <summary>The samples the identifier analyzes: from <see cref="LeadIn"/> before the onset on (everything when no onset was found).</summary>
        public float[] IdentificationSamples()
        {
            long start = _onset < 0 ? 0 : Math.Max(0, _onset - (long)(LeadIn.TotalSeconds * rate));
            var samples = new float[_monoSamples - start];
            long position = 0;
            int written = 0;
            foreach (var chunk in _mono)
            {
                long from = Math.Max(0, start - position);
                if (from < chunk.Length)
                {
                    chunk.AsSpan((int)from).CopyTo(samples.AsSpan(written));
                    written += chunk.Length - (int)from;
                }

                position += chunk.Length;
            }

            return samples;
        }

        private void FindOnset()
        {
            while (_onset < 0 && _scanned + _frame <= _monoSamples)
            {
                double sum = 0;
                long position = 0;
                long end = _scanned + _frame;
                foreach (var chunk in _mono)
                {
                    long from = Math.Max(_scanned, position);
                    long to = Math.Min(end, position + chunk.Length);
                    for (long i = from; i < to; i++)
                    {
                        float s = chunk[i - position];
                        sum += s * s;
                    }

                    position += chunk.Length;
                    if (position >= end)
                    {
                        break;
                    }
                }

                if (Math.Sqrt(sum / _frame) >= OnsetLevel)
                {
                    _onset = _scanned;
                }
                else
                {
                    _scanned = end;
                }
            }
        }

        // Before the onset: drops the oldest pieces while the rest still holds MaxLeadingAudio.
        private void DropLeadingAudio()
        {
            long keep = (long)(MaxLeadingAudio.TotalSeconds * rate);
            while (Pieces.Count > 1 && _monoSamples - _mono[0].Length >= keep)
            {
                int length = _mono[0].Length;
                Dropped += Pieces[0].Duration;
                Pieces.RemoveAt(0);
                _mono.RemoveAt(0);
                _monoSamples -= length;
                _scanned = Math.Max(0, _scanned - length);
            }
        }
    }
}
