using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sharplight.Audio;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Tokenizers.Spm;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// ai-sage's GigaAM ASR checkpoints (<c>model_type: gigaam</c>, remote code <c>GigaAMModel</c>). GigaAM-v3's conformer checkpoints map to the
/// FastConformer encoder (see <c>GigaAmHfMapping.Conformer.cs</c>); the dual-head ones with a Zapformer encoder (GigaAM-v4 with its
/// <c>rnnt</c> (main) and <c>ctc</c> revisions) → canonical <c>conformer_asr</c> with <c>encoder.type</c> "zapformer" (<c>ConformerAsrAdapter</c>,
/// <c>ZapformerEncoder</c>), full-context inference. The configuration is the release's Hydra tree under <c>cfg</c>: the torchaudio log-mel front end
/// (HTK mel filters, a periodic Hann window, frames not centered, ln(max(mel, 1e-9)), no normalization), the encoder and two heads, <c>e2e</c>
/// (punctuated, cased text) and <c>raw</c> (normalized text), each with its own SentencePiece tokenizer. The e2e head and <c>e2e_tokenizer.model</c>
/// are imported (blank = the tokenizer's size, the last class); the raw head is skipped. Language-conditioned checkpoints
/// (GigaAM-Multilingual-v2) get the encoder's language prompt (<c>prompt.*</c>: the release's slot vector of a language tag), the language
/// embedding, the FiLM projections of their layers and the late fusion MLP (<c>encoder.language.*</c>). Streaming-only (causal, not
/// dual-mode) encoders are rejected.
/// </summary>
internal sealed partial class GigaAmHfMapping : IHfArchitectureMapping
{
    /// <summary>The imported head.</summary>
    internal const string Head = "e2e";

    /// <summary>The longest window of the encoder, in seconds (GigaAM's <c>transcribe</c> takes up to 30 s; longer recordings go window by window).</summary>
    private const int WindowSeconds = 30;

    private static readonly Dictionary<string, string> s_layerModules = new(StringComparer.Ordinal)
    {
        ["feed_forward1.in_proj"] = "ff1.up",
        ["feed_forward1.out_proj"] = "ff1.down",
        ["feed_forward2.in_proj"] = "ff2.up",
        ["feed_forward2.out_proj"] = "ff2.down",
        ["self_attn.in_norm"] = "attention.norm",
        ["self_attn.qk_in_proj"] = "attention.qk",
        ["self_attn.vg_in_proj"] = "attention.vg",
        ["self_attn.out_proj"] = "attention.o",
        ["conv_module.in_proj"] = "conv.in",
        ["conv_module.depthwise_conv"] = "conv.depthwise",
        ["conv_module.out_proj"] = "conv.out",
        ["norm"] = "norm",
    };

    private static readonly Dictionary<string, string> s_frontendModules = new(StringComparer.Ordinal)
    {
        ["conv1"] = "conv0",
        ["conv2"] = "conv1",
        ["conv3"] = "conv2",
        ["convnext.depthwise_conv"] = "convnext.depthwise",
        ["convnext.pointwise_conv1"] = "convnext.pointwise1",
        ["convnext.pointwise_conv2"] = "convnext.pointwise2",
        ["out"] = "out",
    };

    /// <inheritdoc/>
    public string Architecture => "conformer_asr";

    /// <inheritdoc/>
    public IReadOnlyList<string> ModelTypes { get; } = ["gigaam"];

    /// <inheritdoc/>
    public bool NeedsTokenizer => false;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(HfConfig config)
    {
        if (!TryCfg(config, out var cfg))
        {
            yield return "gigaam: no cfg.";
            yield break;
        }

        if (IsConformer(cfg))
        {
            foreach (string problem in ValidateConformer(cfg, cfg.GetProperty("encoder")))
            {
                yield return problem;
            }

            if (!cfg.TryGetProperty("preprocessor", out var conformerPre) || !SupportedFrontEnd(conformerPre))
            {
                yield return "gigaam: only the uncentered HTK log-mel front end without filter normalization is supported.";
            }

            yield break;
        }

        if (!cfg.TryGetProperty("encoder", out var encoder) || !Target(encoder).EndsWith("ZapformerEncoder", StringComparison.Ordinal))
        {
            yield return $"gigaam: only Zapformer and conformer encoders are supported (this checkpoint has {Target(encoder)}).";
            yield break;
        }

        if (!cfg.TryGetProperty("heads", out var heads) || !heads.TryGetProperty(Head, out var head))
        {
            yield return "gigaam: only the dual-head ASR models are supported (no heads.e2e; SSL and emotion checkpoints have no transcription head).";
            yield break;
        }

        if (!Target(head).EndsWith("RNNTHead", StringComparison.Ordinal) && !Target(head).EndsWith("CTCHead", StringComparison.Ordinal))
        {
            yield return $"gigaam: unknown head {Target(head)}.";
        }

        if (head.TryGetProperty("decoder", out var decoder) && Int(decoder, "pred_rnn_layers", 1) != 1)
        {
            yield return "gigaam: only one prediction LSTM layer is supported.";
        }

        if (Conditioning(cfg) is { } language)
        {
            if (!language.TryGetProperty("languages", out var languages) || languages.ValueKind != JsonValueKind.Array
                || Int(language, "num_slots", 0) <= languages.GetArrayLength() || Int(language, "embedding_dim", 0) <= 0)
            {
                yield return "gigaam: language_conditioning needs languages, num_slots (more than the languages) and embedding_dim.";
            }

            if (Enabled(language, "film") && Str(language.GetProperty("film"), "placement", "every_n") is not ("every_n" or "all" or "custom"))
            {
                yield return $"gigaam: unknown FiLM placement '{Str(language.GetProperty("film"), "placement", "")}'.";
            }

            if (Enabled(language, "film") && Str(language.GetProperty("film"), "placement", "every_n") == "custom"
                && (!language.GetProperty("film").TryGetProperty("layers", out var filmLayers) || filmLayers.ValueKind != JsonValueKind.Array))
            {
                yield return "gigaam: a custom FiLM placement needs a list of layers.";
            }

            if (Enabled(language, "late_fusion") && (Str(language.GetProperty("late_fusion"), "fusion", "mlp") != "mlp"
                || Str(language.GetProperty("late_fusion"), "activation", "relu") != "relu"))
            {
                yield return "gigaam: only the ReLU MLP late fusion is supported.";
            }

            if (language.TryGetProperty("default_tag", out var tag) && tag.ValueKind == JsonValueKind.String
                && LanguageSlots(language).All(s => s.Tag != tag.GetString()!.Trim().ToLowerInvariant()))
            {
                yield return $"gigaam: the default language '{tag.GetString()}' is not one of the languages.";
            }
        }

        if (Bool(encoder, "causal") && !Bool(encoder, "dual_mode"))
        {
            yield return "gigaam: streaming-only (causal, not dual-mode) Zapformer encoders are not supported.";
        }

        if (!cfg.TryGetProperty("preprocessor", out var pre) || !SupportedFrontEnd(pre))
        {
            yield return "gigaam: only the uncentered HTK log-mel front end without filter normalization is supported.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(HfConfig c, HuggingFaceImportOptions options)
    {
        var cfg = Cfg(c);
        if (IsConformer(cfg))
        {
            return ConformerHyperParameters(cfg);
        }

        string p = Architecture + ".";
        var enc = cfg.GetProperty("encoder");
        long[] downsampling = Tuple(enc, "downsampling_factor", "1,2,4,2");
        int count = downsampling.Length;
        long[] dims = Tuple(enc, "encoder_dim", "320,512,768,512", count);
        long[] heads = Tuple(enc, "num_heads", "4,4,4,4", count);
        long[] queryDims = enc.TryGetProperty("query_head_dim", out var q) && q.ValueKind != JsonValueKind.Null
            ? Tuple(enc, "query_head_dim", "", count)
            : dims.Zip(heads, (d, h) => d / h).ToArray();
        long[] layers = Tuple(enc, "num_encoder_layers", "6,8,14,8", count);
        int hidden = enc.TryGetProperty("embed_dim", out var embed) && embed.ValueKind == JsonValueKind.Number ? embed.GetInt32() : (int)dims[0];
        string activation = Str(enc, "activation", "swish").Equals("silu", StringComparison.OrdinalIgnoreCase) ? "silu" : "swish";
        var head = cfg.GetProperty("heads").GetProperty(Head);
        bool ctc = Target(head).EndsWith("CTCHead", StringComparison.Ordinal);
        int classes = ctc ? Int(head, "num_classes", 0) : Int(head.GetProperty("joint"), "num_classes", 0);
        var hp = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [p + "encoder.type"] = "zapformer",
            [p + "hidden_size"] = hidden,
            [p + "encoder.layer_count"] = (int)layers.Sum(),
            [p + "encoder.stacks.layers"] = layers,
            [p + "encoder.stacks.dims"] = dims,
            [p + "encoder.stacks.downsampling"] = downsampling,
            [p + "encoder.stacks.heads"] = heads,
            [p + "encoder.stacks.query_head_dim"] = queryDims,
            [p + "encoder.stacks.value_head_dim"] = Tuple(enc, "value_head_dim", "96,96,96,96", count),
            [p + "encoder.stacks.kernels"] = Tuple(enc, "conv_params", "31,31,15,31", count),
            [p + "encoder.frontend.causal"] = Bool(enc, "causal_frontend"),
            [p + "encoder.mlp.activation"] = activation,
            [p + "encoder.norm_eps"] = 1e-6f,
            [p + "decoder.type"] = ctc ? "ctc" : "rnnt",
            [p + "decoder.blank_id"] = classes - 1,
        };
        AddFrontEnd(hp, cfg.GetProperty("preprocessor"));
        if (Conditioning(cfg) is { } language)
        {
            // The language tag becomes a normalized slot vector (the encoder's language prompt); "auto" is slot 0, the languages follow, a mix
            // such as "ru-en" averages its slots.
            var slots = LanguageSlots(language);
            string defaultTag = language.TryGetProperty("default_tag", out var tag) && tag.ValueKind == JsonValueKind.String
                ? tag.GetString()!.Trim().ToLowerInvariant()
                : "auto";
            hp[p + "prompt.count"] = Int(language, "num_slots", 0);
            hp[p + "prompt.default_id"] = slots.First(s => s.Tag == defaultTag).Slot;
            hp[p + "prompt.dictionary"] = string.Join(",", slots.Select(s => $"{s.Tag}={s.Slot}"));
            hp[p + "prompt.mix"] = true;
            if (Enabled(language, "film"))
            {
                var film = language.GetProperty("film");
                int total = (int)layers.Sum();
                int every = Int(film, "every_n", 4);
                hp[p + "encoder.language.film_layers"] = Str(film, "placement", "every_n") switch
                {
                    "all" => Enumerable.Range(0, total).Select(i => (long)i).ToArray(),
                    "custom" => film.GetProperty("layers").EnumerateArray().Select(e => e.GetInt64()).ToArray(),
                    _ => Enumerable.Range(0, total).Where(i => i % every == every - 1).Select(i => (long)i).ToArray(),
                };
            }
        }

        if (!ctc)
        {
            hp[p + "decoder.layer_count"] = 1;
            hp[p + "decoder.max_symbols_per_step"] = cfg.TryGetProperty("decodings", out var decodings) && decodings.TryGetProperty(Head, out var decoding)
                ? Int(decoding, "max_symbols_per_step", 10)
                : 10;
            hp[p + "joint.activation"] = "relu";
        }

        return hp;
    }

    [GeneratedRegex(@"^model\.encoder\.encoder\.encoders\.(\d+)\.layers\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex LayerName();

    [GeneratedRegex(@"^model\.encoder\.encoder\.encoders\.(\d+)\.layers\.(\d+)\.conv_module\.weighted_mean\.weights$")]
    private static partial Regex MeanWeightsName();

    [GeneratedRegex(@"^model\.encoder\.encoder\.encoders\.(\d+)\.(proj\.weight|input_scale|residual_scales)$")]
    private static partial Regex StackName();

    [GeneratedRegex(@"^model\.encoder\.encoder\.rope_bank\.tables\.ed(\d+)_S\d+_b\d+\.(cos|sin)$")]
    private static partial Regex RopeName();

    [GeneratedRegex(@"^model\.encoder\.encoder_embed\.(.+)\.(weight|bias)$")]
    private static partial Regex FrontendName();

    [GeneratedRegex(@"^model\.encoder\.language_film\.projections\.(\d+)\.(weight|bias)$")]
    private static partial Regex FilmName();

    [GeneratedRegex(@"^model\.heads\.e2e\.decoder\.lstm\.(weight|bias)_(ih|hh)_l(\d+)$")]
    private static partial Regex LstmName();

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, WeightInfo> MapWeights(HfConfig c, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HuggingFaceImportOptions options)
    {
        if (IsConformer(Cfg(c)))
        {
            return ConformerWeights(tensors);
        }

        long[] layers = Tuple(Cfg(c).GetProperty("encoder"), "num_encoder_layers", "6,8,14,8");
        long[] firstLayer = new long[layers.Length];
        for (int s = 1; s < layers.Length; s++)
        {
            firstLayer[s] = firstLayer[s - 1] + layers[s - 1];
        }

        long Layer(Match m) => firstLayer[int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture)] + int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture);

        var weights = new HfWeightCollector();
        foreach (var (name, tensor) in tensors)
        {
            var w = tensor.ToWeightInfo();
            // Skipped: the raw head, the preprocessor's buffers and the per-stack copies of the rope tables (the shared bank has them all).
            if (!name.StartsWith("model.", StringComparison.Ordinal) || name.StartsWith("model.heads.raw.", StringComparison.Ordinal)
                || name.StartsWith("model.preprocessor.", StringComparison.Ordinal)
                || (name.Contains(".rope_bank.", StringComparison.Ordinal) && name.Contains(".encoders.", StringComparison.Ordinal)))
            {
                continue;
            }

            if (LayerName().Match(name) is { Success: true } layer)
            {
                if (!s_layerModules.TryGetValue(layer.Groups[3].Value, out var module))
                {
                    throw new NotSupportedException($"gigaam: tensor '{name}' has no canonical mapping.");
                }

                weights.Add(WeightTransforms.Plain(w, $"encoder.layers.{Layer(layer)}.{module}.{layer.Groups[4].Value}"));
            }
            else if (MeanWeightsName().Match(name) is { Success: true } mean)
            {
                weights.Add(WeightTransforms.Plain(w, $"encoder.layers.{Layer(mean)}.conv.mean_weights"));
            }
            else if (StackName().Match(name) is { Success: true } stack)
            {
                weights.Add(WeightTransforms.Plain(w, $"encoder.stacks.{stack.Groups[1].Value}.{stack.Groups[2].Value}"));
            }
            else if (RopeName().Match(name) is { Success: true } rope)
            {
                // [1, 1, positions, dq / 2] → [positions, dq / 2].
                weights.Add(w.As($"encoder.rope.{rope.Groups[1].Value}.{rope.Groups[2].Value}", new Shape(w.Shape[2], w.Shape[3])));
            }
            else if (FrontendName().Match(name) is { Success: true } frontend && s_frontendModules.TryGetValue(frontend.Groups[1].Value, out var part))
            {
                string target = $"encoder.frontend.{part}.{frontend.Groups[2].Value}";
                weights.Add(w.Shape.Rank == 4 && w.Shape[2].Fixed == 1 && w.Shape[3].Fixed == 1
                    ? w.As(target, new Shape(w.Shape[0], w.Shape[1]))
                    : WeightTransforms.Plain(w, target));
            }
            else if (FilmName().Match(name) is { Success: true } film)
            {
                weights.Add(WeightTransforms.Plain(w, $"encoder.layers.{film.Groups[1].Value}.film.{film.Groups[2].Value}"));
            }
            else if (LstmName().Match(name) is { Success: true } lstm)
            {
                string gate = lstm.Groups[2].Value == "ih" ? "input" : "hidden";
                weights.Add(WeightTransforms.Plain(w, $"decoder.lstm.{lstm.Groups[3].Value}.{gate}.{lstm.Groups[1].Value}"));
            }
            else
            {
                weights.Add(name switch
                {
                    "model.encoder.encoder.out_norm.scale" or "model.encoder.encoder.out_norm.eps" => w.As("encoder.out_norm." + Suffix(name), new Shape(1)),
                    "model.language_embedding.weight" => WeightTransforms.Plain(w, "encoder.language.embedding"),
                    "model.language_fusion.kernel.0.weight" or "model.language_fusion.kernel.0.bias" => WeightTransforms.Plain(w, "encoder.language.fusion.up." + Suffix(name)),
                    "model.language_fusion.kernel.3.weight" or "model.language_fusion.kernel.3.bias" => WeightTransforms.Plain(w, "encoder.language.fusion.down." + Suffix(name)),
                    "model.heads.e2e.decoder.embed.weight" => WeightTransforms.Plain(w, "decoder.embedding.weight"),
                    "model.heads.e2e.joint.enc.weight" or "model.heads.e2e.joint.enc.bias" => WeightTransforms.Plain(w, "joint.encoder." + Suffix(name)),
                    "model.heads.e2e.joint.pred.weight" or "model.heads.e2e.joint.pred.bias" => WeightTransforms.Plain(w, "decoder.projection." + Suffix(name)),
                    "model.heads.e2e.joint.joint_net.1.weight" or "model.heads.e2e.joint.joint_net.1.bias" => WeightTransforms.Plain(w, "joint.output." + Suffix(name)),
                    // The CTC head is a kernel-1 Conv1d [classes, E, 1].
                    "model.heads.e2e.decoder_layers.0.weight" => w.As("ctc.weight", new Shape(w.Shape[0], w.Shape[1])),
                    "model.heads.e2e.decoder_layers.0.bias" => WeightTransforms.Plain(w, "ctc.bias"),
                    _ => throw new NotSupportedException($"gigaam: tensor '{name}' has no canonical mapping."),
                });
            }
        }

        return weights.Weights;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> MapAttachments(HfConfig config, string directory)
    {
        var pre = Cfg(config).GetProperty("preprocessor");
        int rate = Int(pre, "sample_rate", 16000);
        int fft = Int(pre, "n_fft", rate / 40);
        int mels = Int(pre, "features", 64);
        double low = pre.TryGetProperty("lowfreq", out var lf) && lf.ValueKind == JsonValueKind.Number ? lf.GetDouble() : 0.0;
        double? high = pre.TryGetProperty("highfreq", out var hf) && hf.ValueKind == JsonValueKind.Number ? hf.GetDouble() : null;
        if (IsConformer(Cfg(config)))
        {
            return ConformerAttachments(mels, fft, rate, low, high, Int(pre, "win_length", rate / 40));
        }

        return new Dictionary<string, IWeightSource>(StringComparer.Ordinal)
        {
            ["feature-extractor/mel-filters"] = new MemoryWeightSource(
                () => MemoryMarshal.AsBytes(HtkMelFilterBank.Create(mels, fft, rate, low, high).AsSpan()).ToArray()),
        };
    }

    /// <summary>
    /// The e2e head's vocabulary with the blank as a control token after it: the SentencePiece pieces of its tokenizer file (RNN-T revision), or the
    /// characters of the decoding's <c>vocabulary</c> (CTC revision; the space as ▁).
    /// </summary>
    public void AddMetadata(IDictionary<string, object> metadata, HfConfig config, string directory)
    {
        var cfg = Cfg(config);
        bool hasDecoding = TryDecoding(cfg, out var decoding);
        if (hasDecoding && decoding.TryGetProperty("vocabulary", out var vocabulary) && vocabulary.ValueKind == JsonValueKind.Array
            && (!decoding.TryGetProperty("model_path", out var path) || path.ValueKind == JsonValueKind.Null))
        {
            string[] chars = vocabulary.EnumerateArray().Select(v => v.GetString()!.Replace(' ', '▁')).ToArray();
            metadata["tokenizer.model"] = "unigram";
            metadata["tokenizer.tokens"] = (string[])[.. chars, "<blank>"];
            metadata["tokenizer.scores"] = new float[chars.Length + 1];
            metadata["tokenizer.token_type"] = (int[])[.. Enumerable.Repeat(1, chars.Length), 3];
            metadata["tokenizer.add_space_prefix"] = false;
            return;
        }

        string file = hasDecoding && decoding.TryGetProperty("model_path", out var modelPath) && modelPath.GetString() is { } named
            ? Path.GetFileName(named)
            : "e2e_tokenizer.model";
        string full = Path.Combine(directory, file);
        if (!File.Exists(full))
        {
            throw new FileNotFoundException($"gigaam: the {Head} head's tokenizer '{file}' is missing.", full);
        }

        var spm = SentencePieceModelFile.Read(full);
        metadata["tokenizer.model"] = "unigram";
        metadata["tokenizer.tokens"] = (string[])[.. spm.Pieces, "<blank>"];
        metadata["tokenizer.scores"] = (float[])[.. spm.Scores, 0f];
        // User-defined pieces (GigaAM-Multilingual-v2's punctuation and its bare "▁" word separator) decode like normal ones in SentencePiece
        // (the marker becomes a space), so they are imported as normal pieces.
        metadata["tokenizer.token_type"] = (int[])[.. spm.Types.Select(t => t == 4 ? 1 : t), 3];
        metadata["tokenizer.add_space_prefix"] = spm.AddDummyPrefix;
        int unknown = Array.IndexOf(spm.Types, 2);
        if (unknown >= 0)
        {
            metadata["tokenizer.unknown_token_id"] = unknown;
        }
    }

    /// <summary>torchaudio's uncentered HTK log-mel front end without filter normalization (GigaAM's FeatureExtractor).</summary>
    private static bool SupportedFrontEnd(JsonElement pre)
        => !Bool(pre, "center", true) && Str(pre, "mel_scale", "htk") == "htk"
           && (!pre.TryGetProperty("mel_norm", out var melNorm) || melNorm.ValueKind == JsonValueKind.Null);

    /// <summary>The front end's hyper-parameters: torchaudio's log-mel spectrogram, ln(max(mel, 1e-9)), windows of up to <see cref="WindowSeconds"/>.</summary>
    private void AddFrontEnd(Dictionary<string, object> hp, JsonElement pre)
    {
        string p = Architecture + ".";
        int rate = Int(pre, "sample_rate", 16000);
        int hop = Int(pre, "hop_length", rate / 100);
        hp[p + "audio.features"] = "log-mel";
        hp[p + "audio.sample_rate"] = rate;
        hp[p + "audio.fft_size"] = Int(pre, "n_fft", rate / 40);
        hp[p + "audio.window_size"] = Int(pre, "win_length", rate / 40);
        hp[p + "audio.periodic_window"] = true;
        hp[p + "audio.hop_length"] = hop;
        hp[p + "audio.mel_bins"] = Int(pre, "features", 64);
        hp[p + "audio.center"] = false;
        hp[p + "audio.drop_last_frame"] = false;
        hp[p + "audio.pad_mode"] = "constant";
        hp[p + "audio.log_base"] = "e";
        hp[p + "audio.log_floor"] = 1e-9;
        hp[p + "audio.dynamic_range"] = 0.0;
        hp[p + "audio.log_offset"] = 0.0;
        hp[p + "audio.log_scale"] = 1.0;
        hp[p + "audio.mel_normalize"] = "none";
        hp[p + "audio.variable_length"] = true;
        hp[p + "audio.max_frames"] = WindowSeconds * (long)rate / hop;
        hp[p + "audio.chunk_samples"] = WindowSeconds * rate;
    }

    private static string Target(JsonElement node)
        => node.ValueKind == JsonValueKind.Object && node.TryGetProperty("_target_", out var t) ? t.GetString() ?? "" : "";

    /// <summary>The <c>language_conditioning</c> node when FiLM or late fusion is enabled.</summary>
    private static JsonElement? Conditioning(JsonElement cfg)
        => cfg.TryGetProperty("language_conditioning", out var language) && language.ValueKind == JsonValueKind.Object
            && (Enabled(language, "film") || Enabled(language, "late_fusion"))
            ? language
            : null;

    /// <summary>The release's language slots: "auto" = 0, the languages from 1 in order, and its alias "kz" for "kk".</summary>
    private static List<(string Tag, int Slot)> LanguageSlots(JsonElement language)
    {
        var slots = new List<(string Tag, int Slot)> { ("auto", 0) };
        if (language.TryGetProperty("languages", out var languages) && languages.ValueKind == JsonValueKind.Array)
        {
            slots.AddRange(languages.EnumerateArray().Select((e, i) => (e.GetString()!.Trim().ToLowerInvariant(), i + 1)));
        }

        if (slots.Find(s => s.Tag == "kk") is { Tag: not null } kk && slots.All(s => s.Tag != "kz"))
        {
            slots.Add(("kz", kk.Slot));
        }

        return slots;
    }

    private static bool Enabled(JsonElement language, string part)
        => language.TryGetProperty(part, out var v) && v.ValueKind == JsonValueKind.Object && Bool(v, "enabled");

    private static string Suffix(string name) => name[(name.LastIndexOf('.') + 1)..];

    private static int Int(JsonElement element, string key, int fallback)
        => element.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : fallback;

    private static bool Bool(JsonElement element, string key, bool fallback = false)
        => element.TryGetProperty(key, out var v) ? v.ValueKind == JsonValueKind.True || (v.ValueKind != JsonValueKind.False && fallback) : fallback;

    private static string Str(JsonElement element, string key, string fallback)
        => element.TryGetProperty(key, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : fallback;

    /// <summary>A Hydra tuple: "a,b,c", a list or one number (repeated <paramref name="count"/> times when given).</summary>
    private static long[] Tuple(JsonElement element, string key, string fallback, int count = 0)
    {
        long[] values = !element.TryGetProperty(key, out var v) || v.ValueKind == JsonValueKind.Null
            ? fallback.Split(',').Select(s => long.Parse(s, CultureInfo.InvariantCulture)).ToArray()
            : v.ValueKind switch
            {
                JsonValueKind.String => v.GetString()!.Split(',').Select(s => long.Parse(s.Trim(), CultureInfo.InvariantCulture)).ToArray(),
                JsonValueKind.Array => v.EnumerateArray().Select(e => e.GetInt64()).ToArray(),
                _ => [v.GetInt64()],
            };
        return count > 0 && values.Length == 1 ? Enumerable.Repeat(values[0], count).ToArray() : values;
    }
}
