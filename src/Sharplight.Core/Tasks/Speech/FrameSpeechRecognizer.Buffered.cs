using System.Buffers;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Models;

namespace Sharplight.Speech;

internal sealed partial class FrameSpeechRecognizer
{
    /// <summary>
    /// NeMo's buffered streaming of a transducer trained with limited attention context (Parakeet Unified, <c>chunked_limited_with_rc</c>; NeMo's
    /// <c>speech_to_text_streaming_infer_rnnt.py</c>, as transcribe.cpp runs it). The audio is consumed in chunks of <see cref="Geometry.Chunk"/> encoder rows;
    /// the first step takes a chunk and the right context. Each step computes the features of a window of samples — up to <see cref="Geometry.Left"/> rows of
    /// left context, the chunk and <see cref="Geometry.Right"/> rows of right context, normalized over the window as the offline front end normalizes a recording —
    /// and runs <see cref="WellKnown.EncodeWindowGraph"/> over it: a row attends to the keys of its chunk (chunks of the window counted from its first row), the
    /// left context before it and the right context after it, and rows past the window's whole rows are not encoded (NeMo masks them). The chunk's rows are
    /// decoded with the transducer state of the previous chunks, so the decoded text is final; the right context's rows are decoded from a copy of that state
    /// for the partial text. At the end the remaining audio and the right context become the last chunk, followed by a right context of silence. The
    /// encoder's convolutions see the window's edges, so the rows differ slightly from the offline encoder's, as the model was trained.
    /// </summary>
    private sealed class BufferedLiveStream : ILiveStream
    {
        private readonly FrameSpeechRecognizer _owner;
        private readonly SpeechEncoder _encoder;
        private readonly Geometry _geometry;
        private readonly LiveWords _words;
        private readonly List<float> _samples = [];
        private readonly int _rowSamples;
        private readonly long _leftSamples;
        private readonly long _chunkSamples;
        private readonly long _rightSamples;
        private long _sampleBase;
        private long _nextRead;
        private long _contextLeft;
        private long _contextChunk;
        private long _contextRight;
        private bool _started;
        private int _decodedRows;
        private int _skip;

        public BufferedLiveStream(FrameSpeechRecognizer owner, SpeechEncoder encoder, Geometry geometry, SpeechRecognitionOptions options)
        {
            _owner = owner;
            _encoder = encoder;
            _geometry = geometry;
            _words = new LiveWords(owner, options);
            _rowSamples = owner._settings.RowFrames * owner._features.HopLength;
            _leftSamples = (long)geometry.Left * _rowSamples;
            _chunkSamples = (long)geometry.Chunk * _rowSamples;
            _rightSamples = (long)geometry.Right * _rowSamples;
            owner._transducer!.Reset(owner._settings.Blank);
        }

        /// <inheritdoc/>
        public long Received { get; private set; }

        /// <inheritdoc/>
        public void Append(ReadOnlySpan<float> samples)
        {
            _samples.AddRange(samples);
            Received += samples.Length;
        }

        /// <inheritdoc/>
        public List<SpeechRecognitionUpdate> Advance(bool end, CancellationToken cancellationToken)
        {
            var updates = new List<SpeechRecognitionUpdate>();
            var tokens = new List<AlignedToken>();
            List<AlignedToken> tentative = [];
            int tentativeEnd = _decodedRows;
            while (true)
            {
                long step = _started ? _chunkSamples : _chunkSamples + _rightSamples;
                if (_nextRead + step > Received)
                {
                    break;
                }

                cancellationToken.ThrowIfCancellationRequested();
                tentative = Step(step, last: false, padding: 0, tokens, cancellationToken, out tentativeEnd);
            }

            if (end && (_nextRead < Received || _contextRight > 0))
            {
                Step(Received - _nextRead, last: true, padding: _rightSamples, tokens, cancellationToken, out _);
                tentativeEnd = _decodedRows;
            }

            _words.Collect(tokens, tentative, end, Math.Max(tentativeEnd, _decodedRows), Received, updates);
            return updates;
        }

        // One step over `count` new samples (NeMo's add_frames_get_removed_ and the decoding of the chunk). Returns the tentative tokens of the right context.
        private List<AlignedToken> Step(long count, bool last, long padding, List<AlignedToken> tokens, CancellationToken cancellationToken, out int tentativeEnd)
        {
            _contextLeft += _contextChunk;
            _contextChunk = 0;
            _contextRight += count;
            if (last)
            {
                _contextChunk = _contextRight;
                _contextRight = 0;
            }
            else
            {
                _contextChunk = _chunkSamples;
                _contextRight -= _chunkSamples;
            }

            _contextLeft -= Math.Max(_contextLeft + _contextChunk + _contextRight - (_leftSamples + _chunkSamples + _rightSamples), 0);
            _contextChunk += padding;

            long windowEnd = _nextRead + count + padding;
            long total = _contextLeft + _contextChunk + _contextRight;
            long windowStart = windowEnd - total;
            int validRows = (int)(total / _rowSamples);
            int leftRows = (int)(_contextLeft / _rowSamples);
            int chunkRows = (int)(_contextChunk / _rowSamples);
            List<AlignedToken> tentative = [];
            tentativeEnd = _decodedRows;
            int rows = validRows > 0 ? Encode(windowStart, total, validRows) : 0;
            if (rows > leftRows)
            {
                int available = rows - leftRows;
                int decode = last ? available : Math.Min(chunkRows, available);
                var output = _encoder.Output;
                int width = _encoder.Width;
                var network = _owner._transducer!;
                TransducerDecoding.Continue(network, _owner._settings, output.Slice(leftRows * width, decode * width), _decodedRows, ref _skip, tokens,
                    cancellationToken);
                _decodedRows += decode;
                tentativeEnd = _decodedRows;
                if (!last && available > decode)
                {
                    // The right context's rows, decoded from a copy of the state: they are encoded again (with more context) as the next chunk.
                    var snapshot = network.Snapshot();
                    int skip = _skip;
                    tentative = [];
                    TransducerDecoding.Continue(network, _owner._settings, output.Slice((leftRows + decode) * width, (available - decode) * width), _decodedRows,
                        ref skip, tentative, cancellationToken);
                    network.Restore(snapshot);
                    tentativeEnd = _decodedRows + available - decode;
                }
            }

            _nextRead += count;
            _started = true;
            Trim(_nextRead - _leftSamples - _chunkSamples - _rightSamples);
            return tentative;
        }

        // The features of samples [start, start + total) (silence past the received ones), normalized over the window, and the encoder over the frames of its
        // whole rows; returns the encoded rows. The window's samples and the encoder input are rented from ArrayPool<float>.Shared for the step.
        private int Encode(long start, long total, int validRows)
        {
            AudioFeatures features;
            float[] window = ArrayPool<float>.Shared.Rent((int)total);
            try
            {
                var samples = window.AsSpan(0, (int)total);
                samples.Clear();
                long from = Math.Max(start, _sampleBase);
                long to = Math.Min(start + total, Received);
                if (to > from)
                {
                    CollectionsMarshal.AsSpan(_samples)[(int)(from - _sampleBase)..(int)(to - _sampleBase)].CopyTo(samples[(int)(from - start)..]);
                }

                features = _owner._features.Extract(samples);
            }
            finally
            {
                ArrayPool<float>.Shared.Return(window);
            }

            using var owned = features;
            int frames = Math.Min(features.Frames, validRows * _owner._settings.RowFrames);
            while (frames > _encoder.MinFrames && _encoder.RowsOf(frames) > validRows)
            {
                frames--;
            }

            if (frames < _encoder.MinFrames)
            {
                return 0;
            }

            int rows = (int)_encoder.RowsOf(frames);
            int length = _encoder.Channels * frames;
            float[] buffer = ArrayPool<float>.Shared.Rent(length);
            try
            {
                features.CopyWindow(0, frames, buffer.AsSpan(0, length));
                _encoder.Encode(buffer.AsSpan(0, length), frames, Spans(rows));
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buffer);
            }

            return rows;
        }

        // NeMo's chunked_limited_with_rc mask: row q of chunk q / C sees keys [chunk start − L, chunk end + R], within the window.
        private int[] Spans(int rows)
        {
            int chunk = _geometry.Chunk;
            var spans = new int[2 * rows];
            for (int q = 0; q < rows; q++)
            {
                int chunkStart = q / chunk * chunk;
                int first = Math.Max(0, chunkStart - _geometry.Left);
                int last = Math.Min(rows - 1, chunkStart + chunk - 1 + _geometry.Right);
                spans[2 * q] = first;
                spans[(2 * q) + 1] = last - first + 1;
            }

            return spans;
        }

        // Drops the samples before `keep` (no later window starts earlier).
        private void Trim(long keep)
        {
            int drop = (int)Math.Min(_samples.Count, keep - _sampleBase);
            if (drop > 0)
            {
                _samples.RemoveRange(0, drop);
                _sampleBase += drop;
            }
        }

        /// <summary>A menu of the encoder component's configuration (<c>windowLeft</c>, <c>windowChunk</c>, <c>windowRight</c>), empty when missing.</summary>
        /// <param name="component">The encoder component.</param>
        /// <param name="key">The configuration key.</param>
        public static long[] Menu(ModelComponent component, string key)
            => component.Config.TryGetValue(key, out var value) && value.ValueKind == System.Text.Json.JsonValueKind.Array
                ? [.. value.EnumerateArray().Select(e => e.GetInt64())]
                : [];

        /// <summary>The frames of the longest window of <paramref name="component"/>'s menus (left, chunk and twice the right context, the last step's silence).</summary>
        /// <param name="component">The encoder component.</param>
        /// <param name="rowFrames">Feature frames per encoder row.</param>
        public static int FrameBound(ModelComponent component, int rowFrames)
        {
            static long Max(long[] menu) => menu.Length > 0 ? menu.Max() : 0;
            long rows = Max(Menu(component, "windowLeft")) + Max(Menu(component, "windowChunk"))
                + (2 * Max(Menu(component, "windowRight"))) + 2;
            return (int)(rows * rowFrames);
        }

        /// <summary>The window of a buffered stream, in encoder rows: left context, chunk and right context.</summary>
        /// <param name="Left">Rows of left context.</param>
        /// <param name="Chunk">Rows per chunk (decoded per step).</param>
        /// <param name="Right">Rows of right context (the lookahead).</param>
        public sealed record Geometry(int Left, int Chunk, int Right)
        {
            /// <summary>
            /// The trained geometry for an update interval: the largest left context, the chunk whose duration is closest to the interval (the shorter one on a
            /// tie) and the right context of the same size (else the smallest larger one, else the largest).
            /// </summary>
            /// <param name="component">The encoder component (menus <c>windowLeft</c>, <c>windowChunk</c>, <c>windowRight</c>).</param>
            /// <param name="interval">The requested update interval.</param>
            /// <param name="rowSeconds">Seconds per encoder row.</param>
            public static Geometry Choose(ModelComponent component, TimeSpan interval, double rowSeconds)
            {
                long[] lefts = Menu(component, "windowLeft");
                long[] chunks = Menu(component, "windowChunk");
                long[] rights = Menu(component, "windowRight");
                if (lefts.Length == 0 || chunks.Length == 0 || rights.Length == 0)
                {
                    throw new InvalidDataException("The encoder has no buffered streaming menus (windowLeft, windowChunk, windowRight).");
                }

                double target = interval.TotalSeconds;
                long chunk = chunks.Where(c => c > 0).OrderBy(c => Math.Abs((c * rowSeconds) - target)).ThenBy(c => c).First();
                long right = rights.Contains(chunk) ? chunk : rights.Where(r => r > chunk).DefaultIfEmpty(rights.Max()).Min();
                return new Geometry((int)lefts.Max(), (int)chunk, (int)right);
            }
        }
    }
}
