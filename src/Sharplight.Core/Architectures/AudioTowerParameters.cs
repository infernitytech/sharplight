using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// The canonical hyper-parameters of the audio tower of an audio language model. Two towers: "chunked-conv2d" (Qwen3-ASR's Whisper-derived
/// encoder): log-mel frames cut into chunks of <see cref="ChunkFrames"/> frames, each chunk subsampled by <see cref="ConvCount"/> strided 3×3
/// convolutions over (mel bins, frames) with GELU, flattened and projected, plus a sinusoid table restarted in every chunk; then pre-norm
/// transformer layers whose attention stays within windows of <see cref="WindowFrames"/> frames (<see cref="ChunkedAudioTowerGraph"/>).
/// "whisper" (Voxtral): Whisper's encoder over one fixed window of <see cref="WindowFrames"/> frames, then every <see cref="Downsample"/> rows
/// concatenated (<see cref="WhisperAudioTowerGraph"/>). Both end with a LayerNorm and a two-layer GELU projector into the language model's
/// embedding width; the rows replace the audio placeholder tokens of the prompt (<see cref="AudioPromptSettings"/>).
/// </summary>
/// <remarks>
/// Keys under <c>{arch}.audio.</c>: <c>tower</c> ("chunked-conv2d", "whisper", "causal", "whisper-pooled", "whisper-chunked" or "waveform-frames"; the presence of the tower), <c>layer_count</c>,
/// <c>hidden_size</c>, <c>head_count</c>, optional <c>norm_eps</c> (default 1e-5), <c>activation</c> (default "gelu"), <c>mel_bins</c>;
/// chunked: <c>chunk_frames</c> (default 100), <c>window_frames</c> (default 800); whisper: <c>window_frames</c> (default 3000),
/// <c>downsample</c> (default 4); whisper-pooled: <c>window_frames</c> (default 3000), <c>pool_step</c>, <c>attention_chunk_rows</c>; plus the feature-extractor keys of <see cref="SpeechRecognitionDescription"/> and the prompt keys of
/// <see cref="AudioPromptSettings"/>.
/// Weights (prefix <c>audio.</c>): chunked: <c>conv.{i}.weight</c> [O, C, 3 (mel), 3 (frames)] as torch's Conv2d stores them and
/// <c>conv.{i}.bias</c>, <c>conv_out.weight</c> [hidden, O · mel bins after the convolutions] (channel-major flattening, no bias); whisper:
/// <c>conv.{i}.weight</c> [O, C, 3] with biases and <c>position_embedding.weight</c> [rows, hidden]. Then per layer <c>layers.{i}.</c>
/// <c>input_norm</c>, <c>attention.{q,k,v,o}</c> (biases optional), <c>post_attention_norm</c>, <c>mlp.{up,down}</c>; <c>output_norm</c>;
/// <c>projector.1</c> and <c>projector.2</c> (biases optional).
/// </remarks>
internal sealed record AudioTowerParameters
{
    /// <summary>The value of <c>audio.tower</c> for the chunked tower.</summary>
    public const string ChunkedConv2d = "chunked-conv2d";

    /// <summary>The value of <c>audio.tower</c> for the Whisper-encoder tower.</summary>
    public const string Whisper = "whisper";

    /// <summary>
    /// The value of <c>audio.tower</c> for the causal streaming tower (Voxtral Realtime): two causally padded <c>Conv1d</c> layers (strides 1 and 2, GELU), then
    /// rotary RMS-norm layers with SwiGLU MLPs whose attention sees only the last <see cref="SlidingWindow"/> rows; the whole recording is one pass of
    /// variable length (<see cref="CausalAudioTowerGraph"/>).
    /// </summary>
    public const string Causal = "causal";

    /// <summary>
    /// The value of <c>audio.tower</c> for MiniCPM-o's tower (<see cref="PooledWhisperAudioTowerGraph"/>): Whisper's encoder over the real frames of a window of at
    /// most <see cref="WindowFrames"/> frames (variable length), its attention block-causal in chunks of <see cref="AttentionChunkRows"/> rows (every row sees
    /// its own and all earlier chunks), the output LayerNorm, then <c>projector.1</c>, the activation, an average pool over every <see cref="PoolStep"/>
    /// rows and <c>projector.2</c>.
    /// </summary>
    public const string PooledWhisper = "whisper-pooled";

    /// <summary>
    /// The value of <c>audio.tower</c> for the encoder-free tower of Gemma 4 unified (<c>gemma4ua</c>, <see cref="WaveformFramesAudioTowerGraph"/>): the raw
    /// waveform cut into frames of <see cref="Hidden"/> samples (the last one zero-padded), each frame RMS-normed without weight (<see cref="Eps"/>) and
    /// projected by <c>projector.weight</c> into the language model's width: one row per frame. Keys: <c>audio.hidden_size</c> (samples per frame),
    /// <c>audio.norm_eps</c>, <c>audio.sample_rate</c>, optional <c>audio.window_frames</c> (frames per tower pass, default 1500 = 60 s at 40 ms).
    /// </summary>
    public const string WaveformFrames = "waveform-frames";

    /// <summary>
    /// The value of <c>audio.tower</c> for Qwen2.5-Omni's tower (<see cref="ChunkedWhisperAudioTowerGraph"/>): Whisper's encoder over chunks of
    /// <see cref="ChunkFrames"/> frames encoded independently (the sinusoid positions restart and the attention stays in every chunk), then the mean of every
    /// <see cref="PoolStep"/> rows, the output LayerNorm and <c>projector</c>. A recording of up to <see cref="WindowFrames"/> frames is one input of the reference
    /// processor (its log-mel normalized as a whole). Keys: <c>audio.chunk_frames</c> (default 200), <c>audio.window_frames</c> (default 30000),
    /// <c>audio.pool_step</c> (default 2).
    /// </summary>
    public const string ChunkedWhisper = "whisper-chunked";

    /// <summary>
    /// The value of <c>audio.tower</c> for Gemma 4 E2B / E4B's conformer (<c>gemma4a</c>, <see cref="Gemma4AudioTowerGraph"/>): a log-mel front end
    /// (<see cref="Speech.Gemma4AudioFeatures"/>), two strided 3×3 convolutions with channel LayerNorms and ReLU, then <see cref="Layers"/> conformer blocks
    /// (two half-step SiLU FFNs, chunked local self-attention with relative positions and a logit soft cap, a causal depthwise convolution
    /// module), an output projection, a weightless RMS norm and <c>projector.weight</c>. Recordings are encoded in independent segments of
    /// <see cref="WindowFrames"/> log-mel frames (30 s). Keys: <c>audio.layer_count</c>, <c>audio.hidden_size</c>, <c>audio.head_count</c>,
    /// <c>audio.mel_bins</c>, optional <c>audio.norm_eps</c> (default 1e-6), <c>audio.sample_rate</c> (16000), <c>audio.window_frames</c> (3000).
    /// </summary>
    public const string Gemma4Conformer = "gemma4-conformer";

    /// <summary>Whether the tower is chat audio input of a language model (<see cref="PooledWhisper"/>, <see cref="ChunkedWhisper"/>, <see cref="WaveformFrames"/>, <see cref="Gemma4Conformer"/>), not a speech recognizer's.</summary>
    public bool IsChatInput => Tower is PooledWhisper or ChunkedWhisper or WaveformFrames or Gemma4Conformer;

    /// <summary>The sample rate of the waveform the <see cref="WaveformFrames"/> tower takes (<c>audio.sample_rate</c>, default 16000).</summary>
    public int SampleRate { get; init; } = 16000;

    /// <summary>The tower type (<see cref="ChunkedConv2d"/>, <see cref="Whisper"/>, <see cref="Causal"/>, <see cref="PooledWhisper"/>, <see cref="ChunkedWhisper"/> or <see cref="WaveformFrames"/>).</summary>
    public required string Tower { get; init; }

    /// <summary>Consecutive rows concatenated into one before the projector (1 for none).</summary>
    public int Downsample { get; init; } = 1;

    /// <summary>Rows averaged into one between the two projector layers of <see cref="PooledWhisper"/> (<c>audio.pool_step</c>).</summary>
    public int PoolStep { get; init; } = 1;

    /// <summary>Rows per block of <see cref="PooledWhisper"/>'s block-causal attention (<c>audio.attention_chunk_rows</c>; 0: full attention).</summary>
    public int AttentionChunkRows { get; init; }

    /// <summary>The prefix of the tower's weights.</summary>
    public const string WeightPrefix = "audio.";

    /// <summary>Transformer layers.</summary>
    public required int Layers { get; init; }

    /// <summary>Width of the tower's rows.</summary>
    public required int Hidden { get; init; }

    /// <summary>Attention heads.</summary>
    public required int Heads { get; init; }

    /// <summary>LayerNorm epsilon.</summary>
    public required float Eps { get; init; }

    /// <summary>The MLP activation.</summary>
    public required string Activation { get; init; }

    /// <summary>Log-mel frames per convolution chunk.</summary>
    public required int ChunkFrames { get; init; }

    /// <summary>Log-mel frames per attention window (a multiple of <see cref="ChunkFrames"/>).</summary>
    public required int WindowFrames { get; init; }

    /// <summary>The width of one attention head (the causal tower: <c>audio.head_size</c>, whose projections need not span the hidden width).</summary>
    public int HeadSize { get; init; }

    /// <summary>Rows each query of the causal tower sees (0: all earlier rows).</summary>
    public int SlidingWindow { get; init; }

    /// <summary>Feature frames per decoder step of the causal tower (<c>audio.stream.frames_per_token</c>: 8 = 80 ms at a 10 ms hop).</summary>
    public int FramesPerToken { get; init; } = 8;

    /// <summary>Silent steps before the audio (<c>audio.stream.left_pad_tokens</c>) and the delay steps (<c>audio.stream.delay_tokens</c>) of the causal tower.</summary>
    public int LeftPadTokens { get; init; }

    /// <summary>The model's transcription delay in steps (<c>audio.stream.delay_tokens</c>).</summary>
    public int DelayTokens { get; init; }

    /// <summary>Silent steps after the audio (<c>audio.stream.right_pad_tokens</c>).</summary>
    public int RightPadTokens { get; init; }

    /// <summary>The rotary base of the causal tower.</summary>
    public float RopeBase { get; init; } = 10000f;

    /// <summary>Mel bins of the features.</summary>
    public required int MelBins { get; init; }

    /// <summary>Strided convolutions of the subsampling stem.</summary>
    public required int ConvCount { get; init; }

    /// <summary>The tower's parameters, or <see langword="null"/> when the source has no audio tower.</summary>
    /// <param name="src">The model source.</param>
    /// <exception cref="NotSupportedException">The tower type is unknown.</exception>
    public static AudioTowerParameters? From(ModelSource src)
    {
        string tower = src.Arch("audio.tower", "");
        if (tower.Length == 0)
        {
            return null;
        }

        if (tower is not (ChunkedConv2d or Whisper or Causal or PooledWhisper or ChunkedWhisper or WaveformFrames or Gemma4Conformer))
        {
            throw new NotSupportedException($"{src.Architecture}: unknown audio tower '{tower}'.");
        }

        if (tower == Gemma4Conformer)
        {
            return Gemma4ConformerFrom(src);
        }

        if (tower == WaveformFrames)
        {
            int frame = src.Arch<int>("audio.hidden_size");
            int window = src.Arch("audio.window_frames", 1500);
            if (frame < 1 || window < 1)
            {
                throw new InvalidDataException($"{src.Architecture}: audio.hidden_size and audio.window_frames must be positive.");
            }

            if (src.Weight($"{WeightPrefix}projector.weight") is null)
            {
                throw new NotSupportedException($"{src.Architecture}: the waveform-frames audio tower has no projection ('{WeightPrefix}projector.weight').");
            }

            return new AudioTowerParameters
            {
                Tower = tower,
                Layers = 0,
                Hidden = frame,
                Heads = 1,
                Eps = src.Arch("audio.norm_eps", 1e-6f),
                Activation = "none",
                ChunkFrames = window,
                WindowFrames = window,
                MelBins = 0,
                ConvCount = 0,
                SampleRate = src.Arch("audio.sample_rate", 16000),
            };
        }

        int convs = 0;
        while (src.Weight($"{WeightPrefix}conv.{convs}.weight") is not null)
        {
            convs++;
        }

        if (convs == 0)
        {
            throw new NotSupportedException($"{src.Architecture}: the audio tower has no convolution weights ('{WeightPrefix}conv.0.weight').");
        }

        bool chunkedWhisper = tower == ChunkedWhisper;
        bool pooled = tower is PooledWhisper or ChunkedWhisper;
        bool whisper = tower is Whisper or Causal or PooledWhisper;
        int windowFrames = src.Arch("audio.window_frames", whisper || chunkedWhisper ? src.Arch("audio.chunk_samples", 480000) / src.Arch("audio.hop_length", 160) : 800);
        var p = new AudioTowerParameters
        {
            Tower = tower,
            Downsample = pooled ? 1 : whisper ? src.Arch("audio.downsample", 4) : 1,
            PoolStep = pooled ? src.Arch("audio.pool_step", chunkedWhisper ? 2 : 1) : 1,
            AttentionChunkRows = tower == PooledWhisper ? src.Arch("audio.attention_chunk_rows", 0) : 0,
            HeadSize = src.Arch("audio.head_size", src.Arch<int>("audio.hidden_size") / src.Arch<int>("audio.head_count")),
            SlidingWindow = src.Arch("audio.sliding_window", 0),
            RopeBase = src.Arch("audio.rope.base", 10000f),
            FramesPerToken = src.Arch("audio.stream.frames_per_token", 8),
            LeftPadTokens = src.Arch("audio.stream.left_pad_tokens", 0),
            DelayTokens = src.Arch("audio.stream.delay_tokens", 0),
            RightPadTokens = src.Arch("audio.stream.right_pad_tokens", 0),
            Layers = src.Arch<int>("audio.layer_count"),
            Hidden = src.Arch<int>("audio.hidden_size"),
            Heads = src.Arch<int>("audio.head_count"),
            Eps = src.Arch("audio.norm_eps", 1e-5f),
            Activation = src.Arch("audio.activation", "gelu"),
            ChunkFrames = whisper ? windowFrames : src.Arch("audio.chunk_frames", chunkedWhisper ? 200 : 100),
            WindowFrames = windowFrames,
            MelBins = src.Arch<int>("audio.mel_bins"),
            ConvCount = convs,
        };
        if (p.PoolStep < 1 || p.AttentionChunkRows < 0)
        {
            throw new InvalidDataException($"{src.Architecture}: audio.pool_step must be positive and audio.attention_chunk_rows not negative.");
        }

        if (p.WindowFrames % p.ChunkFrames != 0 || (tower != Causal && p.Hidden % p.Heads != 0))
        {
            throw new InvalidDataException($"{src.Architecture}: audio.window_frames must be a multiple of audio.chunk_frames and audio.hidden_size of audio.head_count.");
        }

        return p;
    }

    private static AudioTowerParameters Gemma4ConformerFrom(ModelSource src)
    {
        int convs = 0;
        while (src.Weight($"{WeightPrefix}conv.{convs}.weight") is not null)
        {
            convs++;
        }

        var p = new AudioTowerParameters
        {
            Tower = Gemma4Conformer,
            Layers = src.Arch<int>("audio.layer_count"),
            Hidden = src.Arch<int>("audio.hidden_size"),
            Heads = src.Arch<int>("audio.head_count"),
            Eps = src.Arch("audio.norm_eps", 1e-6f),
            Activation = "silu",
            ChunkFrames = Gemma4AudioTowerGraph.BlockFrames,
            WindowFrames = src.Arch("audio.window_frames", 3000),
            MelBins = src.Arch<int>("audio.mel_bins"),
            ConvCount = convs,
            SampleRate = src.Arch("audio.sample_rate", 16000),
        };
        if (convs != 2 || p.Layers < 1 || p.Hidden % p.Heads != 0 || p.WindowFrames < 1)
        {
            throw new NotSupportedException($"{src.Architecture}: the Gemma 4 audio conformer needs two subsampling convolutions, at least one layer and a hidden size divisible by the heads.");
        }

        if (src.Weight($"{WeightPrefix}projector.weight") is null)
        {
            throw new NotSupportedException($"{src.Architecture}: the Gemma 4 audio conformer has no projection ('{WeightPrefix}projector.weight').");
        }

        return p;
    }

    /// <summary>The configuration of the encoder component that the host-side layout (<see cref="Speech.ChunkedAudioLayout"/>) reads.</summary>
    public IReadOnlyDictionary<string, object> ComponentConfig() => new Dictionary<string, object>(StringComparer.Ordinal)
    {
        ["tower"] = Tower,
        ["downsample"] = Downsample,
        ["chunkFrames"] = ChunkFrames,
        ["windowFrames"] = WindowFrames,
        ["convCount"] = ConvCount,
        ["melBins"] = MelBins,
        ["slidingWindow"] = SlidingWindow,
        ["framesPerToken"] = FramesPerToken,
        ["leftPadTokens"] = LeftPadTokens,
        ["delayTokens"] = DelayTokens,
        ["rightPadTokens"] = RightPadTokens,
        ["poolStep"] = PoolStep,
        ["attentionChunkRows"] = AttentionChunkRows,
    };
}
