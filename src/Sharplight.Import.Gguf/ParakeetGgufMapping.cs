using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// GGUF <c>parakeet</c> files as transcribe.cpp writes them (<c>stt.parakeet.*</c> hyper-parameters, <c>stt.frontend.*</c> log-mel settings,
/// the SentencePiece vocabulary with the blank as its last token, <c>enc.*</c>, <c>pred.*</c> and <c>joint.*</c> tensors; the repositories
/// <c>handy-computer/parakeet-*-gguf</c>) → canonical <c>conformer_asr</c>, the model a Hugging Face Parakeet checkpoint imports to. The
/// file stores no filter bank, so the Slaney bank of the front end's parameters becomes the <c>mel-filters</c> attachment. Transducer
/// heads only (TDT, RNN-T); the LSTM's single bias per layer maps to the input bias. Cache-aware streaming files (Nemotron 3.5 ASR streaming,
/// <c>handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf</c>: <c>chunked_limited</c> attention, causal convolutions with a layer norm, no feature
/// normalization) get the streaming encoder keys a Hugging Face <c>nemotron3_5_asr</c> checkpoint imports to, and their language prompt
/// (<c>stt.parakeet.prompt.*</c>, <c>prompt.mlp.*</c>) the prompt projector, its first layer split into the columns over the encoder rows and over the one-hot.
/// Files of models trained for buffered streaming (Parakeet Unified:
/// <c>encoder.att_context_style</c> <c>chunked_limited_with_rc</c> with the <c>encoder.att_chunk_{left,chunk,right}_choices</c> menus) carry the menus as
/// <c>encoder.attention.window.{left,chunk,right}</c>; offline they run with full attention, as transcribe.cpp runs them.
/// </summary>
internal sealed partial class ParakeetGgufMapping : IGgufArchitectureMapping, IGgufSplitMapping
{
    private const string Parakeet = "stt.parakeet.";
    private const string Frontend = "stt.frontend.";
    private const string MelFilters = "feature-extractor/mel-filters";
    private const int WindowSeconds = 30;

    /// <summary>
    /// The attention lookahead (rows) of streaming files: transformers' <c>default_num_lookahead_tokens</c> and NVIDIA's own GGUF's <c>train_right_ctx</c>
    /// (0.32 s chunks); transcribe.cpp's <c>att_context_right</c> records the offline setting [56, 13] instead, its streaming lookahead is a run-time choice.
    /// </summary>
    internal const int StreamingLookahead = 3;

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["parakeet"];

    /// <inheritdoc/>
    public string Architecture => "conformer_asr";

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        string head = Text(g, Parakeet + "head_kind", "");
        if (head is not ("tdt" or "rnnt"))
        {
            yield return $"The parakeet head '{head}' is not supported (transducer heads tdt and rnnt only).";
        }

        foreach (string reason in ValidateEncoder(g, Parakeet, streaming: true))
        {
            yield return reason;
        }

        if (g.All.ContainsKey(Parakeet + "prompt.num_prompts") && Text(g, Parakeet + "prompt.activation", "relu") != "relu")
        {
            yield return $"The prompt activation '{Text(g, Parakeet + "prompt.activation", "")}' is not supported (relu only).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        var result = EncoderHyperParameters(g, a, Parakeet);
        string head = Text(g, Parakeet + "head_kind", "tdt");
        result[a + "decoder.type"] = head;
        result[a + "decoder.blank_id"] = Int(g, "tokenizer.ggml.blank_token_id");
        result[a + "decoder.layer_count"] = Int(g, Parakeet + "predictor.n_layers", 1);
        result[a + "decoder.max_symbols_per_step"] = Int(g, Parakeet + "tdt.max_symbols", 10);
        result[a + "joint.activation"] = Text(g, Parakeet + "joint.activation", "relu");
        // Parakeet Unified: trained with chunk-limited attention with right context (NeMo's chunked_limited_with_rc) for buffered streaming; offline it
        // runs with full attention (transcribe.cpp and NeMo alike), so only the menus of left context, chunk and right context rows are carried.
        if (Text(g, Parakeet + "encoder.att_context_style", "regular") == "chunked_limited_with_rc"
            && Menu(g, Parakeet + "encoder.att_chunk_left_choices") is { Length: > 0 } left
            && Menu(g, Parakeet + "encoder.att_chunk_chunk_choices") is { Length: > 0 } chunk
            && Menu(g, Parakeet + "encoder.att_chunk_right_choices") is { Length: > 0 } right)
        {
            result[a + "encoder.attention.window.left"] = left;
            result[a + "encoder.attention.window.chunk"] = chunk;
            result[a + "encoder.attention.window.right"] = right;
        }

        if (head == "tdt" && g.All.TryGetValue(Parakeet + "tdt.durations", out var durations) && durations is Array array)
        {
            result[a + "decoder.durations"] = array.Cast<object>().Select(d => Convert.ToInt64(d, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        }

        if (Int(g, Parakeet + "prompt.num_prompts", 0) is > 0 and int prompts)
        {
            var locales = g.All.GetValueOrDefault(Parakeet + "prompt.dictionary.locales") as Array ?? Array.Empty<object>();
            var indices = g.All.GetValueOrDefault(Parakeet + "prompt.dictionary.indices") as Array ?? Array.Empty<object>();
            if (locales.Length != indices.Length)
            {
                throw new InvalidDataException($"transcribe.cpp GGUF: {locales.Length} prompt locales but {indices.Length} indices.");
            }

            var pairs = new List<(string, int)>();
            for (int i = 0; i < locales.Length; i++)
            {
                pairs.Add((Convert.ToString(locales.GetValue(i), System.Globalization.CultureInfo.InvariantCulture)!,
                    Convert.ToInt32(indices.GetValue(i), System.Globalization.CultureInfo.InvariantCulture)));
            }

            AddPrompt(result, a, prompts, Int(g, Parakeet + "prompt.auto_id", 0), pairs);
        }

        return result;
    }

    /// <inheritdoc/>
    public IReadOnlyList<WeightInfo>? Split(string ggufName, WeightInfo tensor, GgufMetadataView g)
        => ggufName == "prompt.mlp.0.weight" ? SplitPromptInput(tensor, Int(g, Parakeet + "encoder.d_model")) : null;

    /// <summary>The language prompt keys of <see cref="Sharplight.Architectures.ConformerAsrAdapter"/>: one-hot size, default slot and the "name=index" dictionary.</summary>
    /// <param name="result">The hyper-parameters to add to.</param>
    /// <param name="a">The canonical prefix.</param>
    /// <param name="count">The one-hot size.</param>
    /// <param name="defaultId">The slot of an unset language (the "auto" slot).</param>
    /// <param name="dictionary">The language tags and their slots.</param>
    internal static void AddPrompt(Dictionary<string, object> result, string a, int count, int defaultId, IEnumerable<(string Name, int Index)> dictionary)
    {
        result[a + "prompt.count"] = count;
        result[a + "prompt.default_id"] = defaultId;
        result[a + "prompt.dictionary"] = string.Join(',', dictionary.Select(p => $"{p.Name}={p.Index.ToString(System.Globalization.CultureInfo.InvariantCulture)}"));
    }

    /// <summary>
    /// The first prompt projector layer [P, hidden + count] (it sees the encoder row concatenated with the one-hot) as the columns over the encoder
    /// rows (<c>prompt.linear_1.hidden.weight</c> [P, hidden]) and over the one-hot (<c>prompt.linear_1.prompt.weight</c> [P, count]), in f32.
    /// </summary>
    /// <param name="tensor">The stored layer, any ggml type.</param>
    /// <param name="hidden">The encoder width.</param>
    internal static IReadOnlyList<WeightInfo> SplitPromptInput(WeightInfo tensor, int hidden)
    {
        long rows = tensor.Shape[0].Fixed;
        long width = tensor.Shape[1].Fixed;
        long prompts = width - hidden;
        if (prompts <= 0)
        {
            throw new InvalidDataException($"transcribe.cpp GGUF: the prompt projector input has {width} columns, not more than the encoder width {hidden}.");
        }

        var values = new Lazy<float[]>(() =>
        {
            using var pooled = tensor.ReadPooled();
            return BlockDecoder.Decode(tensor.Type, pooled.Span);
        });
        byte[] Columns(long from, long count)
        {
            var part = new float[rows * count];
            for (long r = 0; r < rows; r++)
            {
                Array.Copy(values.Value, (r * width) + from, part, r * count, count);
            }

            return MemoryMarshal.AsBytes(part.AsSpan()).ToArray();
        }

        return
        [
            WeightInfo.Derived("prompt.linear_1.hidden.weight", DataType.F32, new Shape(rows, hidden), () => Columns(0, hidden)),
            WeightInfo.Derived("prompt.linear_1.prompt.weight", DataType.F32, new Shape(rows, prompts), () => Columns(hidden, prompts)),
        ];
    }

    /// <summary>The voice-activity head of the "ultra" files (<c>vad.*</c>): recordings are segmented by the pipeline's own detector.</summary>
    public bool IgnoresTensor(string ggufName, GgufMetadataView g) => ggufName.StartsWith("vad.", StringComparison.Ordinal);

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView g) => FilterBank(g);

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (s_modelTensors.TryGetValue(name, out var canonical))
        {
            return canonical;
        }

        var lstm = Lstm().Match(name);
        if (lstm.Success)
        {
            string layer = lstm.Groups[1].Value;
            return lstm.Groups[2].Value switch
            {
                "Wx" => $"decoder.lstm.{layer}.input.weight",
                "Wh" => $"decoder.lstm.{layer}.hidden.weight",
                _ => $"decoder.lstm.{layer}.input.bias",
            };
        }

        return MapEncoderWeightName(name);
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g) => MapEncoderWeight(weight);

    /// <summary>
    /// The canonical FastConformer encoder and NeMo log-mel front-end hyper-parameters of a transcribe.cpp file (<c>{family}encoder.*</c>,
    /// <c>stt.frontend.*</c>) under the prefix <paramref name="a"/>; shared by the <c>parakeet</c> and <c>canary</c> files.
    /// </summary>
    /// <param name="g">The file's metadata.</param>
    /// <param name="a">The canonical prefix, e.g. <c>conformer_asr.</c>.</param>
    /// <param name="family">The family's key prefix, e.g. <c>stt.parakeet.</c>.</param>
    internal static Dictionary<string, object> EncoderHyperParameters(GgufMetadataView g, string a, string family)
    {
        var result = EncoderHyperParameters(a, new FastConformerShape(
            Int(g, family + "encoder.d_model"), Int(g, family + "encoder.n_layers"), Int(g, family + "encoder.n_heads"),
            Int(g, family + "encoder.subsampling_channels", 256), Int(g, family + "encoder.xscaling", 0) != 0,
            Int(g, Frontend + "sample_rate", 16000), Int(g, Frontend + "n_fft", 512), Int(g, Frontend + "win_length", 400), Int(g, Frontend + "hop_length", 160),
            Int(g, Frontend + "num_mels", 128),
            Double.Parse(Convert.ToString(g.All.GetValueOrDefault(Frontend + "pre_emphasis", 0.97), System.Globalization.CultureInfo.InvariantCulture)!, System.Globalization.CultureInfo.InvariantCulture),
            Text(g, Frontend + "normalize", "per_feature") != "none"));
        if (Text(g, family + "encoder.att_context_style", "regular") == "chunked_limited")
        {
            // transcribe.cpp lists the [left, right] pairs it supports; the streaming lookahead is the release's default when the file supports it.
            var choices = (g.All.GetValueOrDefault(family + "encoder.att_context_size_choices") as Array ?? Array.Empty<object>())
                .Cast<object>().Select(v => Convert.ToInt32(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            bool supported = Enumerable.Range(0, choices.Length / 2).Any(i => choices[(2 * i) + 1] == StreamingLookahead);
            int left = Int(g, family + "encoder.att_context_left", 0);
            AddStreaming(result, a, causal: Int(g, family + "encoder.conv_context_right", 4) == 0,
                layerNorm: Text(g, family + "encoder.conv_norm_type", "batch_norm") == "layer_norm",
                leftContext: left,
                lookahead: supported ? StreamingLookahead : Int(g, family + "encoder.att_context_right", 0),
                lookaheads: [.. Enumerable.Range(0, choices.Length / 2).Where(i => choices[2 * i] == left).Select(i => (long)choices[(2 * i) + 1])]);
        }

        return result;
    }

    /// <summary>The cache-aware streaming keys of <see cref="Sharplight.Architectures.ConformerEncoder"/> / <see cref="Sharplight.Architectures.ConformerAsrAdapter"/>.</summary>
    /// <param name="result">The hyper-parameters to add to.</param>
    /// <param name="a">The canonical prefix.</param>
    /// <param name="causal">Causal subsampling and depthwise convolutions.</param>
    /// <param name="layerNorm">The convolution module normalizes with a layer norm instead of a batch norm.</param>
    /// <param name="leftContext">Rows of left attention context.</param>
    /// <param name="lookahead">Rows of attention lookahead (chunks of <c>lookahead + 1</c> rows).</param>
    /// <param name="lookaheads">Every lookahead the model was trained with at this left context (empty: only <paramref name="lookahead"/>).</param>
    internal static void AddStreaming(Dictionary<string, object> result, string a, bool causal, bool layerNorm, int leftContext, int lookahead, long[]? lookaheads = null)
    {
        if (lookaheads is { Length: > 1 })
        {
            result[a + "encoder.attention.lookaheads"] = lookaheads.Distinct().Order().ToArray();
        }

        result[a + "encoder.causal"] = causal;
        if (layerNorm)
        {
            result[a + "encoder.conv.norm"] = "layer";
        }

        result[a + "encoder.attention.chunked"] = true;
        result[a + "encoder.attention.left_context"] = leftContext;
        result[a + "encoder.attention.lookahead"] = lookahead;
    }

    /// <summary>The canonical FastConformer encoder and NeMo log-mel front-end hyper-parameters of the given shape under the prefix <paramref name="a"/>.</summary>
    /// <param name="a">The canonical prefix, e.g. <c>conformer_asr.</c>.</param>
    /// <param name="s">The encoder and front-end settings.</param>
    internal static Dictionary<string, object> EncoderHyperParameters(string a, FastConformerShape s)
    {
        int hidden = s.Hidden;
        long channels = s.Channels;
        int sampleRate = s.SampleRate;
        int hop = s.Hop;
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "hidden_size"] = hidden,
            [a + "encoder.layer_count"] = s.Layers,
            [a + "encoder.attention.head_count"] = s.Heads,
            [a + "encoder.subsampling.strides"] = new long[] { 2, 2, 1, 2, 1 },
            [a + "encoder.subsampling.groups"] = new long[] { 1, channels, 1, channels, 1 },
            [a + "encoder.subsampling.activate"] = new[] { true, false, true, false, true },
            [a + "encoder.input_scale"] = s.InputScaling ? MathF.Sqrt(hidden) : 1f,
            [a + "encoder.mlp.activation"] = "silu",
            [a + "encoder.norm_eps"] = 1e-5f,
            [a + "encoder.conv.norm_eps"] = 1e-5f,
            [a + "audio.features"] = "log-mel",
            [a + "audio.sample_rate"] = sampleRate,
            [a + "audio.fft_size"] = s.FftSize,
            [a + "audio.window_size"] = s.WindowSize,
            [a + "audio.periodic_window"] = false,
            [a + "audio.hop_length"] = hop,
            [a + "audio.mel_bins"] = s.MelBins,
            [a + "audio.preemphasis"] = s.Preemphasis,
            [a + "audio.pad_mode"] = "constant",
            [a + "audio.log_base"] = "e",
            [a + "audio.log_guard"] = Math.Pow(2, -24),
            [a + "audio.dynamic_range"] = 0.0,
            [a + "audio.log_offset"] = 0.0,
            [a + "audio.log_scale"] = 1.0,
            [a + "audio.mel_normalize"] = s.NormalizePerChannel ? "per-channel" : "none",
            [a + "audio.variable_length"] = true,
            [a + "audio.max_frames"] = (long)WindowSeconds * sampleRate / hop,
            [a + "audio.chunk_samples"] = WindowSeconds * sampleRate,
        };
    }

    /// <summary>The reasons the FastConformer encoder and front end of a transcribe.cpp file are not supported.</summary>
    /// <param name="g">The file's metadata.</param>
    /// <param name="family">The family's key prefix, e.g. <c>stt.parakeet.</c>.</param>
    /// <param name="streaming">Whether the family's adapter runs the cache-aware streaming encoder (chunk-limited attention, causal convolutions, layer norm).</param>
    internal static IEnumerable<string> ValidateEncoder(GgufMetadataView g, string family, bool streaming)
    {
        if (Int(g, family + "encoder.subsampling_factor", 8) != 8)
        {
            yield return "Only the 8x subsampling of the FastConformer is supported.";
        }

        string style = Text(g, family + "encoder.att_context_style", "regular");
        string norm = Text(g, family + "encoder.conv_norm_type", "batch_norm");
        int right = Int(g, family + "encoder.conv_context_right", 4);
        if (streaming && style == "chunked_limited")
        {
            // Nemotron 3.5 ASR streaming: causal depthwise convolutions (no right context) normalized by a layer norm.
            if (right != 0 || norm is not ("layer_norm" or "batch_norm"))
            {
                yield return $"The streaming encoder with '{norm}' convolution norm and {right} rows of right convolution context is not supported (causal convolutions only).";
            }
        }
        else
        {
            if (norm != "batch_norm")
            {
                yield return $"The convolution norm '{norm}' is not supported (batch norm only).";
            }

            if (style is not ("regular" or "chunked_limited_with_rc") || right != 4)
            {
                yield return $"The cache-aware streaming encoder ('{style}' attention, causal convolutions) is not supported.";
            }
        }

        if (Text(g, Frontend + "type", "mel") != "mel")
        {
            yield return $"The audio front end '{Text(g, Frontend + "type", "")}' is not supported.";
        }

        if (Text(g, Frontend + "normalize", "per_feature") is not ("per_feature" or "none"))
        {
            yield return $"The feature normalization '{Text(g, Frontend + "normalize", "")}' is not supported (per_feature or none).";
        }
    }

    /// <summary>The Slaney filter bank of the front end's parameters as the <c>mel-filters</c> attachment (the files store none).</summary>
    /// <param name="g">The file's metadata.</param>
    internal static IReadOnlyDictionary<string, IWeightSource> FilterBank(GgufMetadataView g)
        => FilterBank(Int(g, Frontend + "num_mels", 128), Int(g, Frontend + "n_fft", 512), Int(g, Frontend + "sample_rate", 16000));

    /// <summary>The Slaney filter bank of the given front end as the <c>mel-filters</c> attachment.</summary>
    /// <param name="bins">The mel bins.</param>
    /// <param name="fft">The FFT size.</param>
    /// <param name="rate">The sample rate.</param>
    internal static IReadOnlyDictionary<string, IWeightSource> FilterBank(int bins, int fft, int rate)
    {
        return new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
        {
            [MelFilters] = new MemoryWeightSource(() => MemoryMarshal.AsBytes(SlaneyMelFilterBank.Create(bins, fft, rate).AsSpan()).ToArray()),
        };
    }

    /// <summary>Pointwise convolutions are linear layers: [O, C, 1] → [O, C].</summary>
    /// <param name="weight">A mapped weight.</param>
    internal static WeightInfo MapEncoderWeight(WeightInfo weight)
        => weight.Name.Contains(".pointwise", StringComparison.Ordinal) && weight.Name.EndsWith(".weight", StringComparison.Ordinal) && weight.Shape.Rank == 3
            ? weight.As(weight.Name, new Shape(weight.Shape[0], weight.Shape[1]))
            : weight;

    /// <summary>The canonical name of a FastConformer encoder tensor of a transcribe.cpp file (<c>enc.pre_encode.*</c>, <c>enc.blocks.*</c>), or null.</summary>
    /// <param name="name">The GGUF tensor name.</param>
    internal static string? MapEncoderWeightName(string name)
    {
        switch (name)
        {
            case "enc.pre_encode.out.weight":
                return "encoder.subsampling.out.weight";
            case "enc.pre_encode.out.bias":
                return "encoder.subsampling.out.bias";
        }

        var subsampling = Subsampling().Match(name);
        if (subsampling.Success)
        {
            int index = Array.IndexOf(s_subsamplingModules, int.Parse(subsampling.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture));
            return index < 0 ? null : $"encoder.subsampling.{index}.{subsampling.Groups[2].Value}";
        }

        var bias = PositionBias().Match(name);
        if (bias.Success)
        {
            return $"encoder.layers.{bias.Groups[1].Value}.attention.bias_{bias.Groups[2].Value}";
        }

        var block = Block().Match(name);
        if (!block.Success)
        {
            return null;
        }

        string prefix = $"encoder.layers.{block.Groups[1].Value}.";
        string module = block.Groups[2].Value;
        string kind = block.Groups[3].Value;
        if (!s_blockModules.TryGetValue(module, out var mapped))
        {
            return null;
        }

        return prefix + mapped + "." + kind switch
        {
            "running_mean" => "mean",
            "running_var" => "variance",
            _ => kind,
        };
    }

    /// <summary>The blank is the last token; the vocabulary tokens are SentencePiece pieces.</summary>
    public void RefineHyperParameters(Dictionary<string, object> metadata, GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
        => SentencePieceTokenizer(metadata);

    /// <summary>The tokenizer keys of a NeMo SentencePiece BPE vocabulary (pieces with scores, ▁ spaces, no BOS).</summary>
    /// <param name="metadata">The canonical metadata holding the vocabulary.</param>
    internal static void SentencePieceTokenizer(Dictionary<string, object> metadata)
    {
        metadata[CanonicalKeys.TokenizerModel] = "bpe";
        metadata[CanonicalKeys.TokenizerPre] = "default";
        metadata[CanonicalKeys.TokenizerAddSpacePrefix] = true;
        metadata[CanonicalKeys.TokenizerAddBos] = false;
    }

    private static int Int(GgufMetadataView g, string key)
        => g.All.TryGetValue(key, out var value) ? Convert.ToInt32(value, System.Globalization.CultureInfo.InvariantCulture) : throw new InvalidDataException($"transcribe.cpp GGUF: missing '{key}'.");

    private static int Int(GgufMetadataView g, string key, int fallback)
        => g.All.TryGetValue(key, out var value) ? Convert.ToInt32(value, System.Globalization.CultureInfo.InvariantCulture) : fallback;

    // A non-negative integer array, or null when the key is missing.
    private static long[]? Menu(GgufMetadataView g, string key)
        => g.All.TryGetValue(key, out var value) && value is Array array
            ? array.Cast<object>().Select(v => Convert.ToInt64(v, System.Globalization.CultureInfo.InvariantCulture)).Where(v => v >= 0).ToArray()
            : null;

    private static string Text(GgufMetadataView g, string key, string fallback) => g.All.TryGetValue(key, out var value) && value is string text ? text : fallback;

    [GeneratedRegex(@"^enc\.pre_encode\.conv\.(\d+)\.(weight|bias)$")]
    private static partial Regex Subsampling();

    [GeneratedRegex(@"^pred\.lstm\.(\d+)\.(Wx|Wh|bias)$")]
    private static partial Regex Lstm();

    [GeneratedRegex(@"^enc\.blocks\.(\d+)\.attn\.pos_bias_([uv])$")]
    private static partial Regex PositionBias();

    [GeneratedRegex(@"^enc\.blocks\.(\d+)\.(.+)\.(weight|bias|running_mean|running_var)$")]
    private static partial Regex Block();

    /// <summary>The subsampling modules that are convolutions, in the order of NeMo's module list.</summary>
    private static readonly int[] s_subsamplingModules = [0, 2, 3, 5, 6];

    private static readonly Dictionary<string, string> s_blockModules = new(StringComparer.Ordinal)
    {
        ["ff1.linear1"] = "ff1.up",
        ["ff1.linear2"] = "ff1.down",
        ["ff2.linear1"] = "ff2.up",
        ["ff2.linear2"] = "ff2.down",
        ["norm_ff1"] = "ff1_norm",
        ["norm_ff2"] = "ff2_norm",
        ["norm_attn"] = "attention_norm",
        ["norm_conv"] = "conv_norm",
        ["norm_out"] = "output_norm",
        ["attn.linear_q"] = "attention.q",
        ["attn.linear_k"] = "attention.k",
        ["attn.linear_v"] = "attention.v",
        ["attn.linear_out"] = "attention.o",
        ["attn.linear_pos"] = "attention.position",
        ["conv.pointwise1"] = "conv.pointwise1",
        ["conv.pointwise2"] = "conv.pointwise2",
        ["conv.depthwise"] = "conv.depthwise",
        ["conv.bn"] = "conv.norm",
    };

    private static readonly Dictionary<string, string> s_modelTensors = new(StringComparer.Ordinal)
    {
        ["pred.embed.weight"] = "decoder.embedding.weight",
        ["joint.enc.weight"] = "joint.encoder.weight",
        ["joint.enc.bias"] = "joint.encoder.bias",
        ["joint.pred.weight"] = "decoder.projection.weight",
        ["joint.pred.bias"] = "decoder.projection.bias",
        ["joint.out.weight"] = "joint.output.weight",
        ["joint.out.bias"] = "joint.output.bias",
        ["prompt.mlp.0.bias"] = "prompt.linear_1.hidden.bias",
        ["prompt.mlp.2.weight"] = "prompt.linear_2.weight",
        ["prompt.mlp.2.bias"] = "prompt.linear_2.bias",
    };
}
