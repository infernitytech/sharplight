using System.Buffers;
using System.Runtime.InteropServices;

namespace Sharplight.Speech;

internal sealed partial class FrameSpeechRecognizer
{
    /// <summary>
    /// The updates of a native live transcription from its decoded tokens: words whose next word has started (all of them at the end) are final; the word being
    /// spoken, followed by the tentative tokens of audio still to be confirmed, is the partial text.
    /// </summary>
    private sealed class LiveWords
    {
        private readonly FrameSpeechRecognizer _owner;
        private readonly SpeechRecognitionOptions _options;
        private readonly bool _partials;
        private readonly List<AlignedToken> _pending = [];
        private bool _anyFinal;
        private double _wordsEnd;
        private string _partial = "";

        public LiveWords(FrameSpeechRecognizer owner, SpeechRecognitionOptions options)
        {
            _owner = owner;
            _options = options;
            _partials = (options.Live ?? new LiveTranscriptionOptions()).PartialResults;
        }

        /// <summary>Adds the decoded tokens and appends the updates they make.</summary>
        /// <param name="tokens">The new decoded tokens (rows from the stream's start).</param>
        /// <param name="tentative">Tokens of rows that may still be decoded differently (shown in the partial text only).</param>
        /// <param name="end">Whether the audio ended.</param>
        /// <param name="partialEnd">The stream row the partial text reaches (the decoded rows, with the tentative ones).</param>
        /// <param name="received">Samples received so far.</param>
        /// <param name="updates">Receives the updates.</param>
        public void Collect(List<AlignedToken> tokens, IReadOnlyList<AlignedToken> tentative, bool end, int partialEnd, long received, List<SpeechRecognitionUpdate> updates)
        {
            _pending.AddRange(tokens);
            int finished = end ? _pending.Count : 0;
            if (!end)
            {
                for (int i = _pending.Count - 1; i > 0; i--)
                {
                    if (_owner.IsWordStart(_pending[i].Token))
                    {
                        finished = i;
                        break;
                    }
                }
            }

            double frameSeconds = (double)_owner._features.HopLength / _owner.SampleRate;
            double rowSeconds = frameSeconds * _owner._settings.RowFrames;
            var receivedTime = TimeSpan.FromSeconds((double)received / _owner.SampleRate);
            if (finished > 0)
            {
                // The word texts as the update shows them (trimmed, a space before each but the stream's first), so the text is their concatenation.
                var timed = _owner.Words(CollectionsMarshal.AsSpan(_pending)[..finished], 0, rowSeconds, 0, live: true, _anyFinal ? " " : "");
                _pending.RemoveRange(0, finished);
                if (timed.Count > 0)
                {
                    updates.Add(new SpeechRecognitionUpdate
                    {
                        Kind = SpeechRecognitionUpdateKind.Final,
                        Text = Concatenated(timed),
                        Start = timed[0].Start,
                        End = timed[^1].End,
                        Words = timed,
                        Language = _options.Language,
                        Received = receivedTime,
                    });
                    _anyFinal = true;
                    _wordsEnd = timed[^1].End.TotalSeconds;
                }
            }

            if (!_partials)
            {
                return;
            }

            string partial = "";
            var at = TimeSpan.FromSeconds(partialEnd * rowSeconds);
            var from = at;
            if (end)
            {
                tentative = [];
            }

            if (_pending.Count + tentative.Count > 0)
            {
                partial = SingleSpaced(Decode(tentative)).Trim();
                int firstRow = _pending.Count > 0 ? _pending[0].Row : tentative[0].Row;
                from = TimeSpan.FromSeconds(Math.Min(at.TotalSeconds, Math.Max(firstRow * rowSeconds, _wordsEnd)));
                if (partial.Length > 0 && _anyFinal)
                {
                    partial = " " + partial;
                }
            }

            if (partial != _partial || finished > 0)
            {
                _partial = partial;
                updates.Add(new SpeechRecognitionUpdate
                {
                    Kind = SpeechRecognitionUpdateKind.Partial,
                    Text = partial,
                    Start = from,
                    End = at,
                    Language = _options.Language,
                    Received = receivedTime,
                });
            }
        }

        // The text of the pending tokens followed by the tentative ones (ids on the stack, or rented beyond 256).
        private string Decode(IReadOnlyList<AlignedToken> tentative)
        {
            int count = _pending.Count + tentative.Count;
            int[]? rented = null;
            Span<int> ids = count <= 256 ? stackalloc int[count] : (rented = ArrayPool<int>.Shared.Rent(count));
            try
            {
                for (int i = 0; i < _pending.Count; i++)
                {
                    ids[i] = _pending[i].Token;
                }

                for (int i = 0; i < tentative.Count; i++)
                {
                    ids[_pending.Count + i] = tentative[i].Token;
                }

                return _owner._tokenizer.Decode(ids[..count], skipSpecial: true);
            }
            finally
            {
                if (rented is not null)
                {
                    ArrayPool<int>.Shared.Return(rented);
                }
            }
        }

        // The word texts one after the other, in one string.
        private static string Concatenated(List<WordTiming> words)
        {
            if (words.Count == 1)
            {
                return words[0].Text;
            }

            int length = 0;
            foreach (var word in words)
            {
                length += word.Text.Length;
            }

            return string.Create(length, words, static (span, list) =>
            {
                foreach (var word in list)
                {
                    word.Text.CopyTo(span);
                    span = span[word.Text.Length..];
                }
            });
        }
    }
}
