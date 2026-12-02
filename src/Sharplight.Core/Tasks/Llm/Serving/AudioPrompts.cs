using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Audio prompts for the <see cref="InferenceEngine"/> (MiniCPM-o's chat audio input, <see cref="LlmModel.CreateAudioPrompts"/>): expands each recording's
/// marker in a tokenized prompt into openbmb's placeholder layout, <c>&lt;|audio_start|&gt;</c> + <c>&lt;unk&gt;</c> × rows + <c>&lt;|audio_end|&gt;</c>, with
/// the rows as <see cref="GenerationRequest.PromptMedia"/> that the engine encodes with this object's audio tower right before the prompt chunk that needs
/// them. The engine's decoder must take media rows (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with media input). <see cref="WithAudio"/> and
/// <see cref="Placeholder"/> are thread-safe (resampling and hashing run on the caller's thread); the engine alone calls <see cref="Encode"/>.
/// </summary>
/// <remarks>
/// The default layout is openbmb's <c>MiniCPMO.chat</c> (<c>stream_input</c> false): one group per recording. <see cref="ChunkedPlaceholders"/> gives the
/// processor's <c>chunk_input</c> layout of its streaming paths instead: one group per second of audio (<c>get_audio_placeholder</c>, chunk length 1 s).
/// Either way the tower runs with 1-s block-causal attention (<c>audio_chunk_length</c>) and recordings over 30 s are encoded as batched 30-s windows.
/// </remarks>
public sealed class AudioPrompts : IMediaEncoder, IDisposable
{
    /// <summary>The token that opens a recording's placeholder group.</summary>
    public const string AudioStart = "<|audio_start|>";

    /// <summary>The token that closes a recording's placeholder group.</summary>
    public const string AudioEnd = "<|audio_end|>";

    /// <summary>The placeholder of one embedding row inside a group.</summary>
    public const string RowPlaceholder = "<unk>";

    private readonly PooledWhisperAudioEncoder _encoder;
    private readonly bool _ownsEncoder;
    private readonly int _startId;
    private readonly int _endId;
    private readonly int _rowId;
    // The last recording encoded (a recording's groups may be encoded in separate prompt chunks).
    private AudioRecording? _lastRecording;
    private float[]? _lastRows;

    internal AudioPrompts(PooledWhisperAudioEncoder encoder, ITokenizer tokenizer, bool ownsEncoder)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(tokenizer);
        int Id(string piece) => tokenizer.TokenId(piece) ?? throw new NotSupportedException($"The tokenizer has no '{piece}' token for audio prompts.");
        _startId = Id(AudioStart);
        _endId = Id(AudioEnd);
        _rowId = Id(RowPlaceholder);
        StopTokenIds = tokenizer.TokenId("<|tts_eos|>") is int ttsEos ? [ttsEos] : [];
        _encoder = encoder;
        _ownsEncoder = ownsEncoder;
    }

    /// <summary>The sample rate the audio tower takes; <see cref="WithAudio"/> resamples other recordings to it.</summary>
    public int SampleRate => _encoder.SampleRate;

    /// <inheritdoc/>
    public int EmbeddingWidth => _encoder.Width;

    /// <summary>Device memory of the audio tower (its weights and activations).</summary>
    public long DeviceMemoryBytes => _encoder.DeviceMemoryBytes;

    /// <summary>One placeholder group per second of audio (the processor's <c>chunk_input</c> layout) instead of one per recording.</summary>
    public bool ChunkedPlaceholders { get; init; }

    /// <summary>
    /// The prompt text that marks a recording's place before <see cref="WithAudio"/> expands it: <c>&lt;|audio_start|&gt;&lt;|audio_end|&gt;</c>
    /// (an empty group, which the layout never writes otherwise).
    /// </summary>
    public static string Placeholder => AudioStart + AudioEnd;

    /// <summary>
    /// Chat-template variables of a prompt with audio: MiniCPM-o's <c>chat</c> renders such prompts with <c>use_tts_template</c>, which ends the
    /// generation prompt with <c>&lt;|tts_bos|&gt;</c>; the answer then ends with <c>&lt;|tts_eos|&gt;</c> (<see cref="StopTokenIds"/>).
    /// </summary>
    public IReadOnlyDictionary<string, object?> TemplateContext { get; } = new Dictionary<string, object?>(StringComparer.Ordinal) { ["use_tts_template"] = true };

    /// <summary>The tokens that end an answer to a prompt with audio: <c>&lt;|tts_eos|&gt;</c> (<c>chat</c> cuts the answer there), when the vocabulary has it.</summary>
    public IReadOnlyList<int> StopTokenIds { get; }

    /// <summary>The embedding rows of a recording (the placeholder rows it fills), without encoding it.</summary>
    /// <param name="audio">The recording, at any rate and channel count.</param>
    public int RowsFor(AudioBuffer audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        long frames = (long)audio.FrameCount * SampleRate / audio.SampleRate;
        return _encoder.RowsFor((int)Math.Min(frames, int.MaxValue));
    }

    /// <summary>
    /// The request with its prompt's audio markers expanded: <see cref="GenerationRequest.PromptTokens"/> holds one <see cref="Placeholder"/> per recording
    /// (the two tokens, in order); the result has one placeholder row per embedding row, in groups, and the groups as <see cref="GenerationRequest.PromptMedia"/>.
    /// A request without recordings is returned as is. Images of the same request must be expanded first (<see cref="ImagePrompts.WithImages"/>) when they
    /// change the rows before the audio; this method keeps existing media and shifts them.
    /// </summary>
    /// <param name="request">The request with audio markers.</param>
    /// <param name="recordings">The recordings, in marker order (converted to mono at <see cref="SampleRate"/>).</param>
    /// <exception cref="ArgumentException">The number of markers differs from the number of recordings, or a recording is empty.</exception>
    /// <exception cref="NotSupportedException">The request has per-row positions, media weights or lookahead (the audio layout needs none of them).</exception>
    public GenerationRequest WithAudio(GenerationRequest request, IReadOnlyList<AudioBuffer> recordings)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(recordings);
        if (recordings.Count == 0)
        {
            return request;
        }

        if (!request.PromptPositions.IsEmpty || !request.PromptMediaWeights.IsEmpty || !request.PromptLookahead.IsEmpty)
        {
            throw new NotSupportedException("Audio prompts do not combine with per-row positions, media weights or lookahead.");
        }

        var tokens = request.PromptTokens.Span;
        var markers = new List<int>();
        for (int i = 0; i + 1 < tokens.Length; i++)
        {
            if (tokens[i] == _startId && tokens[i + 1] == _endId)
            {
                markers.Add(i);
            }
        }

        if (markers.Count != recordings.Count)
        {
            throw new ArgumentException($"The prompt has {markers.Count} audio placeholders for {recordings.Count} recordings.", nameof(recordings));
        }

        var prepared = recordings.Select(Prepare).ToList();
        var output = new List<int>(tokens.Length + prepared.Sum(r => r.Rows + 2 * Groups(r.Rows).Length));
        var media = new List<PromptMedia>();
        var existing = request.PromptMedia.OrderBy(m => m.Start).ToList();
        int nextExisting = 0;
        int at = 0;
        for (int k = 0; k <= markers.Count; k++)
        {
            int end = k < markers.Count ? markers[k] : tokens.Length;
            // Media before this marker keep their rows, shifted by what the earlier recordings added.
            int shift = output.Count - at;
            while (nextExisting < existing.Count && existing[nextExisting].Start < end)
            {
                var m = existing[nextExisting++];
                if (m.Start + m.Content.Rows > end)
                {
                    throw new ArgumentException("An audio placeholder lies inside the rows of another media content.", nameof(request));
                }

                media.Add(m with { Start = m.Start + shift });
            }

            for (int i = at; i < end; i++)
            {
                output.Add(tokens[i]);
            }

            if (k == markers.Count)
            {
                break;
            }

            var recording = prepared[k];
            int first = 0;
            foreach (int rows in Groups(recording.Rows))
            {
                output.Add(_startId);
                media.Add(new PromptMedia(output.Count, new AudioMedia(this, recording, first, rows, GroupHash(recording.Hash, first, rows))));
                for (int r = 0; r < rows; r++)
                {
                    output.Add(_rowId);
                }

                output.Add(_endId);
                first += rows;
            }

            at = end + 2;
        }

        return request with { PromptTokens = output.ToArray(), PromptMedia = media };
    }

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">A content was not created by this object.</exception>
    public IReadOnlyList<float[]> Encode(IReadOnlyList<MediaContent> contents)
    {
        ArgumentNullException.ThrowIfNull(contents);
        int width = _encoder.Width;
        var result = new float[contents.Count][];
        for (int i = 0; i < contents.Count; i++)
        {
            if (contents[i] is not AudioMedia group || group.Owner != this)
            {
                throw new ArgumentException("The content was not created by this audio prompt builder.", nameof(contents));
            }

            if (!ReferenceEquals(_lastRecording, group.Recording))
            {
                var rows = _encoder.Encode(group.Recording.Samples);
                if (rows.Rows != group.Recording.Rows)
                {
                    throw new InvalidOperationException($"The audio tower gave {rows.Rows} rows for a recording counted as {group.Recording.Rows}.");
                }

                _lastRows = rows.Values;
                _lastRecording = group.Recording;
            }

            result[i] = _lastRows.AsSpan(group.FirstRow * width, group.Rows * width).ToArray();
        }

        // Keep only what a later chunk of the same prompt may still need.
        if (contents.Count > 0 && contents[^1] is AudioMedia last && last.FirstRow + last.Rows >= last.Recording.Rows)
        {
            _lastRecording = null;
            _lastRows = null;
        }

        return result;
    }

    /// <summary>Disposes the audio tower when owned.</summary>
    public void Dispose()
    {
        if (_ownsEncoder)
        {
            _encoder.Dispose();
        }
    }

    /// <summary>The rows of each placeholder group of a recording of <paramref name="rows"/> rows.</summary>
    private int[] Groups(int rows) => ChunkedPlaceholders ? _encoder.Layout.PlaceholderGroups(rows) : [rows];

    private AudioRecording Prepare(AudioBuffer audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        var samples = audio.ToModelInput(SampleRate).Samples.ToArray();
        int rows = _encoder.RowsFor(samples.Length);
        if (rows == 0)
        {
            throw new ArgumentException($"A recording of {samples.Length} samples at {SampleRate} Hz is too short for one audio row.", nameof(audio));
        }

        using var sha = Sha256.Create();
        sha.AppendData(MemoryMarshal.AsBytes(samples.AsSpan()));
        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        return new AudioRecording(samples, MemoryMarshal.Read<UInt128>(digest), rows);
    }

    /// <summary>The content hash of rows <paramref name="first"/> … of a recording (the tower's rows depend on the samples alone).</summary>
    private static UInt128 GroupHash(UInt128 recording, int first, int rows)
    {
        using var sha = Sha256.Create();
        Span<byte> header = stackalloc byte[24];
        MemoryMarshal.Write(header, in recording);
        MemoryMarshal.Write(header[16..], in first);
        MemoryMarshal.Write(header[20..], in rows);
        sha.AppendData(header);
        Span<byte> digest = stackalloc byte[32];
        sha.GetHashAndReset(digest);
        return MemoryMarshal.Read<UInt128>(digest);
    }
}
