using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Audio prompts for the <see cref="InferenceEngine"/> (chat audio input, <see cref="LlmModel.CreateAudioPrompts"/>): expands each recording's marker in a
/// tokenized prompt into the model's placeholder layout, a group of begin token + row placeholder × rows + end token, with the rows as
/// <see cref="GenerationRequest.PromptMedia"/> that the engine encodes with this object's audio tower right before the prompt chunk that needs them.
/// MiniCPM-o (openbmb's layout): marker <c>&lt;|audio_start|&gt;&lt;|audio_end|&gt;</c> (<see cref="Placeholder"/>), groups
/// <c>&lt;|audio_start|&gt;</c> + <c>&lt;unk&gt;</c> × rows + <c>&lt;|audio_end|&gt;</c>. Gemma 4 unified (<c>gemma4ua</c>): the chat template's
/// <c>&lt;|audio|&gt;</c> per audio part is the marker, the group <c>&lt;|audio&gt;</c> + <c>&lt;|audio|&gt;</c> × rows + <c>&lt;audio|&gt;</c>, and the rows
/// stay causal on a decoder whose media rows are otherwise bidirectional (<see cref="CausalRows"/>; llama.cpp's <c>mtmd_decode_use_non_causal</c>).
/// Qwen2.5-Omni: the template's <c>&lt;|audio_bos|&gt;&lt;|AUDIO|&gt;&lt;|audio_eos|&gt;</c> is the marker, the group <c>&lt;|audio_bos|&gt;</c> +
/// <c>&lt;|AUDIO|&gt;</c> × rows + <c>&lt;|audio_eos|&gt;</c>, on the text positions of an M-RoPE prompt.
/// The engine's decoder must take media rows (<see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with media input).
/// <see cref="WithAudio"/> and <see cref="Placeholder"/> are thread-safe (resampling and hashing run on the caller's thread); the engine alone calls
/// <see cref="Encode"/>.
/// </summary>
/// <remarks>
/// The default layout is one group per recording (openbmb's <c>MiniCPMO.chat</c> with <c>stream_input</c> false). <see cref="ChunkedPlaceholders"/> gives
/// one group per second of audio instead (the processor's <c>chunk_input</c> layout of its streaming paths, <c>get_audio_placeholder</c>). MiniCPM-o's
/// tower runs with 1-s block-causal attention (<c>audio_chunk_length</c>) and encodes recordings over 30 s as batched 30-s windows.
/// </remarks>
internal sealed class AudioPrompts : IMediaEncoder, IDisposable
{
    /// <summary>The token that opens a recording's placeholder group in MiniCPM-o's layout.</summary>
    public const string AudioStart = "<|audio_start|>";

    /// <summary>The token that closes a recording's placeholder group in MiniCPM-o's layout.</summary>
    public const string AudioEnd = "<|audio_end|>";

    /// <summary>The placeholder of one embedding row inside a group in MiniCPM-o's layout.</summary>
    public const string RowPlaceholder = "<unk>";

    private readonly IChatAudioEncoder _encoder;
    private readonly bool _ownsEncoder;
    private readonly int[] _marker;
    private readonly int _startId;
    private readonly int _endId;
    private readonly int _rowId;
    // The last recording encoded (a recording's groups may be encoded in separate prompt chunks).
    private AudioRecording? _lastRecording;
    private float[]? _lastRows;

    internal AudioPrompts(IChatAudioEncoder encoder, ITokenizer tokenizer, bool ownsEncoder, AudioPromptLayout? layout = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(tokenizer);
        layout ??= AudioPromptLayout.MiniCpmo;
        int Id(string piece) => tokenizer.TokenId(piece) ?? throw new NotSupportedException($"The tokenizer has no '{piece}' token for audio prompts.");
        _startId = Id(layout.Begin);
        _endId = Id(layout.End);
        _rowId = Id(layout.Row);
        // A template-written marker may be several special tokens (Qwen2.5-Omni: <|audio_bos|><|AUDIO|><|audio_eos|>).
        _marker = layout.Marker is { } marker ? tokenizer.Encode(marker, addSpecial: false, parseSpecial: true) : [_startId, _endId];
        if (_marker.Length == 0)
        {
            throw new NotSupportedException($"The audio marker '{layout.Marker}' encodes to no tokens.");
        }

        Marker = layout.Marker ?? layout.Begin + layout.End;
        FlattensTurns = layout.Marker is null;
        CausalRows = layout.Causal;
        TemplateContext = layout.TemplateContext;
        ChatTemplate = layout.Template;
        ChunkedPlaceholders = layout.Chunked;
        StopTokenIds = layout.StopToken is { } stop && tokenizer.TokenId(stop) is int stopId ? [stopId] : [];
        _encoder = encoder;
        _ownsEncoder = ownsEncoder;
    }

    /// <summary>The sample rate the audio tower takes; <see cref="WithAudio"/> resamples other recordings to it.</summary>
    public int SampleRate => _encoder.SampleRate;

    /// <inheritdoc/>
    public int EmbeddingWidth => _encoder.Width;

    /// <summary>Device memory of the audio tower (its weights and activations).</summary>
    public long DeviceMemoryBytes => _encoder.DeviceMemoryBytes;

    /// <summary>
    /// One placeholder group per second of audio (the processor's <c>chunk_input</c> layout) instead of one per recording; the layout's default
    /// (MiniCPM-o 2.6's <c>chat</c> writes it, 4.5's does not).
    /// </summary>
    public bool ChunkedPlaceholders { get; init; }

    /// <summary>
    /// MiniCPM-o's marker of a recording's place before <see cref="WithAudio"/> expands it: <c>&lt;|audio_start|&gt;&lt;|audio_end|&gt;</c>
    /// (an empty group, which the layout never writes otherwise). The marker of this object's layout is <see cref="Marker"/>.
    /// </summary>
    public static string Placeholder => AudioStart + AudioEnd;

    /// <summary>
    /// The prompt text that marks a recording's place before <see cref="WithAudio"/> expands it: <see cref="Placeholder"/> for MiniCPM-o, the chat
    /// template's <c>&lt;|audio|&gt;</c> for Gemma 4.
    /// </summary>
    public string Marker { get; }

    /// <summary>
    /// Whether a chat turn with audio becomes one text before the template renders it (MiniCPM-o's <c>chat</c>: parts joined by newlines, recordings as
    /// <see cref="Marker"/>); otherwise the template gets the audio parts (<c>{"type": "audio"}</c>) and writes the marker itself.
    /// </summary>
    public bool FlattensTurns { get; }

    /// <summary>
    /// Whether the recordings' rows stay causal on a decoder with bidirectional media rows (Gemma 4: images see each other, audio does not): requests then
    /// carry an explicit <see cref="GenerationRequest.PromptLookahead"/> (0 for audio rows, each earlier media's rows seeing the rest of its span).
    /// </summary>
    public bool CausalRows { get; }

    /// <summary>
    /// Chat-template variables of a prompt with audio: MiniCPM-o's <c>chat</c> renders such prompts with <c>use_tts_template</c>, which ends the
    /// generation prompt with <c>&lt;|tts_bos|&gt;</c>; the answer then ends with <c>&lt;|tts_eos|&gt;</c> (<see cref="StopTokenIds"/>). Empty for Gemma 4.
    /// </summary>
    public IReadOnlyDictionary<string, object?> TemplateContext { get; }

    /// <summary>
    /// The Jinja chat template a prompt with audio renders with instead of the model's: MiniCPM-o 2.6's <c>chat</c> switches to its remote code's
    /// <c>default_tts_chat_template</c> (no default system prompt, generation prompt <c>&lt;|spk_bos|&gt;&lt;|spk|&gt;&lt;|spk_eos|&gt;&lt;|tts_bos|&gt;</c>)
    /// whenever the messages hold audio, #847. Null: the model's template (with <see cref="TemplateContext"/>).
    /// </summary>
    public string? ChatTemplate { get; }

    /// <summary>The tokens that end an answer to a prompt with audio: MiniCPM-o's <c>&lt;|tts_eos|&gt;</c> (<c>chat</c> cuts the answer there), when the vocabulary has it.</summary>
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
    /// The request with its prompt's audio markers expanded: <see cref="GenerationRequest.PromptTokens"/> holds one <see cref="Marker"/> per recording
    /// (its tokens, in order); the result has one placeholder row per embedding row, in groups, and the groups as <see cref="GenerationRequest.PromptMedia"/>.
    /// A request without recordings is returned as is. Images of the same request must be expanded first (<see cref="ImagePrompts.WithImages"/>) when they
    /// change the rows before the audio; this method keeps existing media and shifts them.
    /// </summary>
    /// <param name="request">The request with audio markers.</param>
    /// <param name="recordings">The recordings, in marker order (converted to mono at <see cref="SampleRate"/>).</param>
    /// <exception cref="ArgumentException">The number of markers differs from the number of recordings, or a recording is empty.</exception>
    /// <exception cref="NotSupportedException">
    /// The request has media weights, or (without <see cref="CausalRows"/>) lookahead: the audio layout needs none of them.
    /// </exception>
    /// <remarks>
    /// Per-row positions (M-RoPE images expanded first, Qwen2.5-Omni) are kept: the group's rows continue from the position of the marker's first token,
    /// stepping each axis as the marker's own tokens do (text positions), and every later row moves by the rows the group adds (TMRoPE without video:
    /// audio rows take one position each, the same on the text axes).
    /// </remarks>
    public GenerationRequest WithAudio(GenerationRequest request, IReadOnlyList<AudioBuffer> recordings)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(recordings);
        if (recordings.Count == 0)
        {
            return request;
        }

        if (!request.PromptMediaWeights.IsEmpty || (!CausalRows && !request.PromptLookahead.IsEmpty))
        {
            throw new NotSupportedException("Audio prompts do not combine with media weights or lookahead.");
        }

        var tokens = request.PromptTokens.Span;
        var markers = new List<int>();
        for (int i = 0; i + _marker.Length <= tokens.Length; i++)
        {
            if (tokens.Slice(i, _marker.Length).SequenceEqual(_marker))
            {
                markers.Add(i);
                i += _marker.Length - 1;
            }
        }

        if (markers.Count != recordings.Count)
        {
            throw new ArgumentException($"The prompt has {markers.Count} audio placeholders for {recordings.Count} recordings.", nameof(recordings));
        }

        var prepared = recordings.Select(Prepare).ToList();
        var output = new List<int>(tokens.Length + prepared.Sum(r => r.Rows + 2 * Groups(r.Rows).Length));
        // Causal audio rows: the earlier lookahead (explicit, or each media's rows seeing the rest of its span) per output row.
        var oldLookahead = CausalRows ? LookaheadOf(request) : null;
        var lookahead = CausalRows ? new List<int>(output.Capacity) : null;
        // Per-row positions (M-RoPE): [rows, axes]; the output's are built alongside the tokens.
        var oldPositions = request.PromptPositions.IsEmpty ? null : request.PromptPositions.ToArray();
        int axes = oldPositions is null ? 0 : oldPositions.Length / Math.Max(1, tokens.Length);
        if (oldPositions is not null && oldPositions.Length != axes * tokens.Length)
        {
            throw new ArgumentException("The prompt positions do not cover the prompt tokens.", nameof(request));
        }

        var positions = oldPositions is null ? null : new List<int>(output.Capacity * axes);
        var shift = new int[axes];
        var media = new List<PromptMedia>();
        var existing = request.PromptMedia.OrderBy(m => m.Start).ToList();
        int nextExisting = 0;
        int at = 0;
        for (int k = 0; k <= markers.Count; k++)
        {
            int end = k < markers.Count ? markers[k] : tokens.Length;
            // Media before this marker keep their rows, shifted by what the earlier recordings added.
            int rowShift = output.Count - at;
            while (nextExisting < existing.Count && existing[nextExisting].Start < end)
            {
                var m = existing[nextExisting++];
                if (m.Start + m.Content.Rows > end)
                {
                    throw new ArgumentException("An audio placeholder lies inside the rows of another media content.", nameof(request));
                }

                media.Add(m with { Start = m.Start + rowShift });
            }

            for (int i = at; i < end; i++)
            {
                output.Add(tokens[i]);
                lookahead?.Add(oldLookahead![i]);
                for (int a = 0; a < axes; a++)
                {
                    positions!.Add(oldPositions![(i * axes) + a] + shift[a]);
                }
            }

            if (k == markers.Count)
            {
                break;
            }

            var recording = prepared[k];
            int first = 0;
            int groupStart = output.Count;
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

            at = end + _marker.Length;
            if (positions is not null)
            {
                // The group's rows step like the marker's tokens from its first one; later rows move by the rows added.
                int added = output.Count - groupStart;
                for (int r = 0; r < added; r++)
                {
                    for (int a = 0; a < axes; a++)
                    {
                        positions.Add(oldPositions![(end * axes) + a] + shift[a] + (r * StepOf(oldPositions, end, a, axes)));
                    }
                }

                for (int a = 0; a < axes; a++)
                {
                    shift[a] += (added - _marker.Length) * StepOf(oldPositions!, end, a, axes);
                }
            }

            while (lookahead is not null && lookahead.Count < output.Count)
            {
                lookahead.Add(0);
            }
        }

        var result = request with { PromptTokens = output.ToArray(), PromptMedia = media };
        if (positions is not null)
        {
            result = result with { PromptPositions = positions.ToArray(), NextPosition = (request.NextPosition ?? tokens.Length) + shift[0] };
        }

        return lookahead is null ? result : result with { PromptLookahead = lookahead.ToArray() };
    }

    /// <summary>
    /// The request with the audio rows of its videos filled (a model that takes audio in video, Qwen2.5-Omni's <c>use_audio_in_video</c>): the layout
    /// (<see cref="ImagePrompts.WithImages"/>) left
    /// one row placeholder token per audio row of each track, interleaved with the frames' rows and not covered by any media; each run of them becomes a
    /// <see cref="GenerationRequest.PromptMedia"/> of the track's rows in order. Tokens and positions stay as they are. Call it after
    /// <see cref="WithAudio"/> (whose groups are media by then). A request without tracks is returned as is.
    /// </summary>
    /// <param name="request">The request with the videos laid out.</param>
    /// <param name="tracks">The videos' audio tracks, in video order (videos without a track left out), each with as many rows as the layout gave it
    /// (<see cref="RowsFor"/> of the track at <see cref="SampleRate"/>).</param>
    /// <exception cref="ArgumentException">The placeholder rows do not match the tracks' rows, or a track is empty.</exception>
    public GenerationRequest WithVideoAudio(GenerationRequest request, IReadOnlyList<AudioBuffer> tracks)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(tracks);
        if (tracks.Count == 0)
        {
            return request;
        }

        var tokens = request.PromptTokens.Span;
        var covered = new bool[tokens.Length];
        foreach (var m in request.PromptMedia)
        {
            covered.AsSpan(m.Start, Math.Min(m.Content.Rows, tokens.Length - m.Start)).Fill(true);
        }

        var prepared = tracks.Select(Prepare).ToList();
        var media = new List<PromptMedia>(request.PromptMedia);
        int track = 0;
        int first = 0;
        int i = 0;
        while (i < tokens.Length)
        {
            if (tokens[i] != _rowId || covered[i])
            {
                i++;
                continue;
            }

            int end = i;
            while (end < tokens.Length && tokens[end] == _rowId && !covered[end])
            {
                end++;
            }

            // A run may hold the end of one track and the start of the next.
            while (i < end)
            {
                if (track == prepared.Count)
                {
                    throw new ArgumentException("The prompt has more video audio rows than the tracks give.", nameof(tracks));
                }

                var recording = prepared[track];
                int rows = Math.Min(end - i, recording.Rows - first);
                media.Add(new PromptMedia(i, new AudioMedia(this, recording, first, rows, GroupHash(recording.Hash, first, rows))));
                i += rows;
                first += rows;
                if (first == recording.Rows)
                {
                    track++;
                    first = 0;
                }
            }
        }

        if (track != prepared.Count)
        {
            throw new ArgumentException("The prompt has fewer video audio rows than the tracks give.", nameof(tracks));
        }

        return request with { PromptMedia = [.. media.OrderBy(m => m.Start)] };
    }

    /// <summary>
    /// How a position axis steps over the marker at <paramref name="row"/>: as from its first to its second token, or for a single-token marker 1 on the axes
    /// that carry the row's text position (equal to the first axis) and 0 on the others.
    /// </summary>
    private int StepOf(int[] positions, int row, int axis, int axes)
        => _marker.Length > 1 ? positions[((row + 1) * axes) + axis] - positions[(row * axes) + axis]
            : positions[(row * axes) + axis] == positions[row * axes] ? 1 : 0;

    /// <summary>
    /// The lookahead of every prompt row of a request before its audio is expanded: its explicit <see cref="GenerationRequest.PromptLookahead"/>, else the
    /// default of a decoder with bidirectional media rows (each media's rows see the rest of its span; a decoder without them ignores the entries).
    /// </summary>
    private static int[] LookaheadOf(GenerationRequest request)
    {
        if (!request.PromptLookahead.IsEmpty)
        {
            return request.PromptLookahead.ToArray();
        }

        var lookahead = new int[request.PromptTokens.Length];
        foreach (var m in request.PromptMedia)
        {
            for (int i = 0; i < m.Content.Rows && m.Start + i < lookahead.Length; i++)
            {
                lookahead[m.Start + i] = m.Content.Rows - 1 - i;
            }
        }

        return lookahead;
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
    private int[] Groups(int rows) => ChunkedPlaceholders ? _encoder.PlaceholderGroups(rows) : [rows];

    private AudioRecording Prepare(AudioBuffer audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        // The recording keeps its own array (it outlives the call); the converted intermediate goes back to its pool.
        float[] samples;
        using (var mono = audio.ConvertTo(SampleRate, 1))
        {
            samples = mono.Samples.ToArray();
        }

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
