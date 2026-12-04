using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tokenizers.Spm;

namespace Sharplight.Import.Gguf;

/// <summary>
/// GGUF <c>asr</c> files as NVIDIA exports its NeMo transducers (<c>asr.encoder.*</c>, <c>asr.preprocessor.*</c>, <c>asr.rnnt.*</c> hyper-parameters, NeMo's
/// module names as tensor names, the SentencePiece model embedded as <c>asr.tokenizer.spm_model</c>; nvidia/nemotron-3.5-asr-streaming-0.6b's
/// <c>nemotron-3.5-asr-streaming-0.6b.q8_0.gguf</c>) → canonical <c>conformer_asr</c>, the model the Hugging Face checkpoint and transcribe.cpp's
/// <c>parakeet</c> file (<see cref="ParakeetGgufMapping"/>) import to: the FastConformer encoder (also the cache-aware streaming one), the RNN-T prediction
/// and joint networks and the language prompt projector. The file's sinusoidal position table and filter bank are not used (the encoder builds its
/// positions, and the Slaney bank of the front end's parameters is the one the other imports use). RNN-T heads only.
/// </summary>
internal sealed partial class NemoAsrGgufMapping : IGgufArchitectureMapping, IGgufSplitMapping
{
    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["asr"];

    /// <inheritdoc/>
    public string Architecture => "conformer_asr";

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        if (Text(g, "head_type", "") != "rnnt")
        {
            yield return $"The NeMo ASR head '{Text(g, "head_type", "")}' is not supported (rnnt only).";
        }

        if (g.Int("encoder.subsampling_factor", 8) != 8)
        {
            yield return "Only the 8x subsampling of the FastConformer is supported.";
        }

        string style = Text(g, "encoder.att_context_style", "regular");
        string norm = Text(g, "encoder.conv_norm", "batch_norm");
        string context = Text(g, "encoder.conv_context", "symmetric");
        bool streaming = style == "chunked_limited" && context == "causal" && norm is "layer_norm" or "batch_norm";
        bool offline = style == "regular" && context != "causal" && norm == "batch_norm";
        if (!streaming && !offline)
        {
            yield return $"The FastConformer encoder with '{style}' attention, '{context}' convolutions and '{norm}' convolution norm is not supported.";
        }

        if (Text(g, "preprocessor.normalize", "NA") is not ("NA" or "none" or "per_feature"))
        {
            yield return $"The feature normalization '{Text(g, "preprocessor.normalize", "")}' is not supported (per_feature or none).";
        }

        if (Text(g, "tokenizer.type", "") != "sentencepiece_bpe" || !g.Has("tokenizer.spm_model"))
        {
            yield return $"The tokenizer '{Text(g, "tokenizer.type", "")}' is not supported (an embedded SentencePiece BPE model only).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        int sampleRate = g.Int("preprocessor.sample_rate", 16000);
        var result = ParakeetGgufMapping.EncoderHyperParameters(a, new FastConformerShape(
            g.Int("encoder.d_model"), g.Int("encoder.n_layers"), g.Int("encoder.n_heads"), g.Int("encoder.subsampling_conv_channels", 256),
            g.Bool("encoder.xscaling", false), sampleRate, g.Int("preprocessor.n_fft", 512),
            Samples(g, "preprocessor.window_size", 0.025, sampleRate), Samples(g, "preprocessor.window_stride", 0.01, sampleRate),
            g.Int("preprocessor.features", 128), Shortest(g.Float("preprocessor.preemph", 0.97f)),
            Text(g, "preprocessor.normalize", "NA") == "per_feature"));
        if (Text(g, "encoder.att_context_style", "regular") == "chunked_limited")
        {
            ParakeetGgufMapping.AddStreaming(result, a, causal: Text(g, "encoder.conv_context", "") == "causal",
                layerNorm: Text(g, "encoder.conv_norm", "batch_norm") == "layer_norm",
                leftContext: g.Int("encoder.train_left_ctx", 0), lookahead: g.Int("encoder.train_right_ctx", ParakeetGgufMapping.StreamingLookahead));
        }

        result[a + "decoder.type"] = "rnnt";
        result[a + "decoder.blank_id"] = g.Int("rnnt.blank_id");
        result[a + "decoder.layer_count"] = g.Int("rnnt.pred_num_layers", 1);
        result[a + "decoder.max_symbols_per_step"] = g.Int("rnnt.max_symbols_per_step", 10);
        result[a + "joint.activation"] = "relu";
        if (g.Int("rnnt.num_prompts", 0) is > 0 and int prompts)
        {
            // "tag:index" entries; an unset language takes the "auto" slot.
            var pairs = (g.Raw("rnnt.prompt_dictionary") as Array ?? Array.Empty<object>()).Cast<object>()
                .Select(e => Convert.ToString(e, CultureInfo.InvariantCulture)!)
                .Select(e => (Name: e[..e.LastIndexOf(':')], Index: int.Parse(e[(e.LastIndexOf(':') + 1)..], CultureInfo.InvariantCulture)))
                .ToList();
            int auto = pairs.Where(p => p.Name == "auto").Select(p => p.Index).FirstOrDefault();
            ParakeetGgufMapping.AddPrompt(result, a, prompts, auto, pairs);
        }

        return result;
    }

    /// <summary>The position table and filter bank the file stores for NeMo's own runtime.</summary>
    public bool IgnoresTensor(string ggufName, GgufMetadataView g) => ggufName is "encoder.pos_enc.pe" or "preprocessor.fb";

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView g)
        => ParakeetGgufMapping.FilterBank(g.Int("preprocessor.features", 128), g.Int("preprocessor.n_fft", 512), g.Int("preprocessor.sample_rate", 16000));

    /// <inheritdoc/>
    public IReadOnlyList<WeightInfo>? Split(string ggufName, WeightInfo tensor, GgufMetadataView g)
        => ggufName == "prompt_kernel.0.weight" ? ParakeetGgufMapping.SplitPromptInput(tensor, g.Int("encoder.d_model")) : null;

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
            string gate = lstm.Groups[1].Value == "ih" ? "input" : "hidden";
            return $"decoder.lstm.{lstm.Groups[2].Value}.{gate}.{lstm.Groups[3].Value}";
        }

        var subsampling = Subsampling().Match(name);
        if (subsampling.Success)
        {
            // NeMo's module list: convolutions 0, 2, 3, 5, 6 between the activations.
            return ParakeetGgufMapping.MapEncoderWeightName($"enc.pre_encode.conv.{subsampling.Groups[1].Value}.{subsampling.Groups[2].Value}");
        }

        var bias = PositionBias().Match(name);
        if (bias.Success)
        {
            return $"encoder.layers.{bias.Groups[1].Value}.attention.bias_{bias.Groups[2].Value}";
        }

        var layer = Layer().Match(name);
        return layer.Success && s_layerModules.TryGetValue(layer.Groups[2].Value, out var module)
            ? $"encoder.layers.{layer.Groups[1].Value}.{module}.{layer.Groups[3].Value}"
            : null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g) => ParakeetGgufMapping.MapEncoderWeight(weight);

    /// <summary>The vocabulary of the embedded SentencePiece model with the blank appended (the transducer's last output), as transcribe.cpp's files store it.</summary>
    public void RefineHyperParameters(Dictionary<string, object> metadata, GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        var model = SentencePieceModelFile.Parse(Convert.FromBase64String(Text(g, "tokenizer.spm_model", "")));
        int blank = g.Int("rnnt.blank_id");
        if (blank != model.Pieces.Length)
        {
            throw new InvalidDataException($"NeMo ASR GGUF: the blank {blank} does not follow the {model.Pieces.Length} SentencePiece pieces.");
        }

        // The language tags the model writes after each sentence (<en-US>, ...) are normal or user-defined pieces of the SentencePiece model, but control
        // tokens of the transformers tokenizer and of transcribe.cpp's files: tags are not text.
        const int Normal = 1;
        const int UserDefined = 4;
        const int Control = 3;
        var types = model.Types.Select((type, i) => type is Normal or UserDefined && IsTag(model.Pieces[i]) ? Control : type).ToArray();
        metadata[CanonicalKeys.TokenizerTokens] = (string[])[.. model.Pieces, "<blank>"];
        metadata[CanonicalKeys.TokenizerScores] = (float[])[.. model.Scores, 0f];
        metadata[CanonicalKeys.TokenizerTokenTypes] = (int[])[.. types, Control];
        metadata[CanonicalKeys.TokenizerUnkId] = Math.Max(0, Array.IndexOf(model.Types, 2));
        metadata["tokenizer.blank_token_id"] = blank;
        ParakeetGgufMapping.SentencePieceTokenizer(metadata);
    }

    // The f32 value as the double it was written as (0.97, not 0.9700000286102295), as the other imports read it.
    private static double Shortest(float value) => double.Parse(value.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);

    // A whole bracketed tag such as "<en-US>" (not "<" itself, not a piece with a word marker).
    private static bool IsTag(string piece) => piece.Length >= 3 && piece[0] == '<' && piece[^1] == '>' && !piece.Contains('\u2581', StringComparison.Ordinal);

    private static int Samples(GgufMetadataView g, string key, double fallback, int sampleRate)
        => (int)Math.Round(Convert.ToDouble(g.Raw(key) ?? fallback, CultureInfo.InvariantCulture) * sampleRate);

    private static string Text(GgufMetadataView g, string key, string fallback) => g.Raw(key) is string text ? text : fallback;

    [GeneratedRegex(@"^decoder\.prediction\.dec_rnn\.lstm\.(ih|hh)_l(\d+)\.(weight|bias)$")]
    private static partial Regex Lstm();

    [GeneratedRegex(@"^encoder\.pre_encode\.conv\.(\d+)\.(weight|bias)$")]
    private static partial Regex Subsampling();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.self_attn\.pos_bias_([uv])$")]
    private static partial Regex PositionBias();

    [GeneratedRegex(@"^encoder\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex Layer();

    private static readonly Dictionary<string, string> s_layerModules = new(StringComparer.Ordinal)
    {
        ["feed_forward1.linear1"] = "ff1.up",
        ["feed_forward1.linear2"] = "ff1.down",
        ["feed_forward2.linear1"] = "ff2.up",
        ["feed_forward2.linear2"] = "ff2.down",
        ["norm_feed_forward1"] = "ff1_norm",
        ["norm_feed_forward2"] = "ff2_norm",
        ["norm_self_att"] = "attention_norm",
        ["norm_conv"] = "conv_norm",
        ["norm_out"] = "output_norm",
        ["self_attn.linear_q"] = "attention.q",
        ["self_attn.linear_k"] = "attention.k",
        ["self_attn.linear_v"] = "attention.v",
        ["self_attn.linear_out"] = "attention.o",
        ["self_attn.linear_pos"] = "attention.position",
        ["conv.pointwise_conv1"] = "conv.pointwise1",
        ["conv.pointwise_conv2"] = "conv.pointwise2",
        ["conv.depthwise_conv"] = "conv.depthwise",
        ["conv.batch_norm"] = "conv.norm",
    };

    private static readonly Dictionary<string, string> s_modelTensors = new(StringComparer.Ordinal)
    {
        ["encoder.pre_encode.out.weight"] = "encoder.subsampling.out.weight",
        ["encoder.pre_encode.out.bias"] = "encoder.subsampling.out.bias",
        ["decoder.prediction.embed.weight"] = "decoder.embedding.weight",
        ["joint.enc.weight"] = "joint.encoder.weight",
        ["joint.enc.bias"] = "joint.encoder.bias",
        ["joint.pred.weight"] = "decoder.projection.weight",
        ["joint.pred.bias"] = "decoder.projection.bias",
        ["joint.joint_net.2.weight"] = "joint.output.weight",
        ["joint.joint_net.2.bias"] = "joint.output.bias",
        ["prompt_kernel.0.bias"] = "prompt.linear_1.hidden.bias",
        ["prompt_kernel.2.weight"] = "prompt.linear_2.weight",
        ["prompt_kernel.2.bias"] = "prompt.linear_2.bias",
    };
}
