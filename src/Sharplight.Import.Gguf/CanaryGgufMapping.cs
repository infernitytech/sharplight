using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// GGUF <c>canary</c> files as transcribe.cpp writes them (<c>stt.canary.encoder.*</c> / <c>decoder.*</c> hyper-parameters,
/// <c>stt.canary.special.*</c> token ids, <c>stt.frontend.*</c> log-mel settings, <c>enc.*</c> FastConformer and <c>dec.*</c> transformer
/// decoder tensors; the repositories <c>handy-computer/canary-*-gguf</c>) → canonical <c>encoder_decoder</c>, the model a Hugging Face
/// Canary checkpoint imports to (<c>CanaryHfMapping</c>: same weight names, keys and prompt). The encoder and front end map as for the
/// <c>parakeet</c> files (<see cref="ParakeetGgufMapping"/>); the decoder's stored sinusoidal table (<c>dec.embed.pos_enc</c>, NeMo's
/// buffer: sin and cos interleaved, scaled by 1 / √hidden, as transcribe.cpp uses it) is the learned-position table. transformers' [sin | cos]
/// table is the same one in its checkpoint's channel order: its conversion permutes the decoder's hidden channels to [even | odd] (#974). Files whose encoder is narrower than the decoder (canary-180m-flash,
/// <c>enc.proj</c>) get the encoder projection. The prompt is NeMo's <c>canary2</c> template (for single-SentencePiece vocabularies the
/// empty decoder context "▁", then start of context, start of transcript, emotion,
/// source and target language, punctuation, no inverse text normalization, no timestamps, no diarization) or, for the older <c>canary</c>
/// format (canary-1b), start of transcript, source language, task (transcribe / translate), target language and punctuation (transcribe.cpp's
/// <c>build_prompt_canary</c>).
/// </summary>
internal sealed partial class CanaryGgufMapping : IGgufArchitectureMapping
{
    private const string Canary = "stt.canary.";
    private const string Special = Canary + "special.";

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["canary"];

    /// <inheritdoc/>
    public string Architecture => "encoder_decoder";

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        foreach (string reason in ParakeetGgufMapping.ValidateEncoder(g, Canary, streaming: false))
        {
            yield return reason;
        }

        string format = Text(g, Canary + "tokenizer.prompt_format", "");
        if (format is not ("canary2" or "canary"))
        {
            yield return $"The Canary prompt format '{format}' is not supported (canary2: canary-1b-v2, canary-1b-flash, canary-180m-flash; canary: canary-1b).";
        }

        if (!Bool(g, Canary + "decoder.pre_ln", true))
        {
            yield return "Only the pre-norm Canary decoder is supported.";
        }

        if (Bool(g, Canary + "decoder.learn_positional_encodings", false))
        {
            yield return "Learned decoder positions are not supported (NeMo's fixed sinusoidal table only).";
        }

        if (Text(g, Canary + "decoder.activation", "relu") is not ("relu" or "silu" or "swish"))
        {
            yield return $"The decoder activation '{Text(g, Canary + "decoder.activation", "")}' is not supported.";
        }

        if (Text(g, "stt.frontend.normalize", "per_feature") != "per_feature")
        {
            yield return $"The feature normalization '{Text(g, "stt.frontend.normalize", "")}' is not supported (per_feature only).";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        var result = ParakeetGgufMapping.EncoderHyperParameters(g, a, Canary);
        int encoderWidth = Int(g, Canary + "encoder.d_model");
        int hidden = Int(g, Canary + "decoder.d_model");
        int heads = Int(g, Canary + "decoder.n_heads");
        int headDim = hidden / heads;
        result[a + "hidden_size"] = hidden;
        if (encoderWidth != hidden)
        {
            result[a + "encoder.hidden_size"] = encoderWidth;
        }

        string activation = Text(g, Canary + "decoder.activation", "relu");
        result[a + "encoder.type"] = "conformer";
        result[a + "encoder.input"] = "audio";
        result[a + "decoder.layer_count"] = Int(g, Canary + "decoder.n_layers");
        result[a + "attention.head_count"] = heads;
        result[a + "attention.head_dim"] = headDim;
        result[a + "attention.scale"] = 1f / MathF.Sqrt(headDim);
        result[a + "norm"] = "layer";
        result[a + "norm_eps"] = 1e-5f;
        result[a + "pre_norm"] = true;
        result[a + "mlp.activation"] = activation == "swish" ? "silu" : activation;
        result[a + "decoder_start_token"] = StartId(g);
        result[a + "context_length"] = Int(g, Canary + "decoder.max_position", 1024);
        result[a + "cross_attention.cached"] = true;
        return result;
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, IWeightSource> SyntheticAttachments(GgufMetadataView g) => ParakeetGgufMapping.FilterBank(g);

    /// <inheritdoc/>
    public string? MapWeightName(string name, GgufMetadataView g)
    {
        if (s_modelTensors.TryGetValue(name, out var canonical))
        {
            return canonical;
        }

        var layer = DecoderLayer().Match(name);
        if (layer.Success)
        {
            return s_layerModules.TryGetValue(layer.Groups[2].Value, out var module)
                ? $"decoder.layers.{layer.Groups[1].Value}.{module}.{layer.Groups[3].Value}"
                : null;
        }

        return ParakeetGgufMapping.MapEncoderWeightName(name);
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g) => ParakeetGgufMapping.MapEncoderWeight(weight);

    /// <summary>The prompt template, languages and stop token of the <c>stt.canary.special.*</c> ids; the vocabulary tokens are SentencePiece pieces.</summary>
    public void RefineHyperParameters(Dictionary<string, object> metadata, GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        metadata[CanonicalKeys.TokenizerModel] = "bpe";
        metadata[CanonicalKeys.TokenizerPre] = "default";
        metadata[CanonicalKeys.TokenizerAddSpacePrefix] = true;
        metadata[CanonicalKeys.TokenizerAddBos] = false;
        int start = StartId(g);
        metadata[SpeechKeys.StartId] = start;
        metadata[SpeechKeys.EndId] = Int(g, Special + "endoftext_id");
        if (IsCanary1(g))
        {
            // canary-1b: <|startoftranscript|> <|source|> <|transcribe|> or <|translate|> <|target|> <|pnc|>.
            metadata[SpeechKeys.TranscribeId] = Int(g, Special + "transcribe_id");
            metadata[SpeechKeys.TranslateId] = Int(g, Special + "translate_id");
            metadata[SpeechKeys.PromptTemplateIds] = (int[])[start, -1, -3, -2, Int(g, Special + "pnc_id")];
        }
        else
        {
            var tokens = metadata.GetValueOrDefault(CanonicalKeys.TokenizerTokens) as string[] ?? [];
            int emotion = Array.IndexOf(tokens, "<|emo:undefined|>");
            if (emotion < 0)
            {
                throw new InvalidDataException("canary GGUF: the vocabulary has no '<|emo:undefined|>'.");
            }

            // NeMo's canary2 formatter renders the empty decoder context of a single-SentencePiece vocabulary (canary-1b-v2) as the piece "▁"
            // before the start of context; aggregate tokenizers (canary-1b-flash, canary-180m-flash) encode it as nothing (#1100, transcribe.cpp's
            // build_prompt_canary2).
            int[] context = [];
            if (Bool(g, Canary + "tokenizer.single_sp", false))
            {
                int space = Array.IndexOf(tokens, "\u2581");
                context = space >= 0 ? [space] : throw new InvalidDataException("canary GGUF: the single-SentencePiece vocabulary has no '\u2581'.");
            }

            metadata[SpeechKeys.PromptTemplateIds] = (int[])
            [
                .. context, start, Int(g, Special + "startoftranscript_id"), emotion, -1, -2, Int(g, Special + "pnc_id"), Int(g, Special + "noitn_id"),
                Int(g, Special + "notimestamp_id"), Int(g, Special + "nodiarize_id"),
            ];
        }

        // The language list: general.languages (single-vocabulary files) or the aggregate tokenizer's sub-vocabulary codes, each with its
        // stt.canary.special.lang.<code>_id.
        var codes = new List<string>();
        foreach (string key in (string[])["general.languages", Canary + "tokenizer.lang_codes"])
        {
            if (g.All.TryGetValue(key, out var value) && value is Array array)
            {
                codes.AddRange(array.Cast<object>().Select(c => Convert.ToString(c, CultureInfo.InvariantCulture)!).Where(c => !codes.Contains(c)));
            }
        }

        var languages = codes.Where(code => g.All.ContainsKey($"{Special}lang.{code}_id")).ToArray();
        metadata[SpeechKeys.Languages] = languages;
        metadata[SpeechKeys.LanguageIds] = languages.Select(code => Int(g, $"{Special}lang.{code}_id")).ToArray();
        metadata[SpeechKeys.DefaultLanguage] = languages.Contains("en") ? "en" : languages.FirstOrDefault() ?? "en";
        metadata[SpeechKeys.MaxTextTokens] = 512;
        // No timestamp tokens: long recordings are cut into encoder windows at quiet points, with 1 s of shared audio on each side of a cut
        // whose words align the two texts (#1461).
        metadata[SpeechKeys.ChunkSeconds] = 30f;
        metadata[SpeechKeys.ChunkSearchSeconds] = 5f;
        metadata[SpeechKeys.ChunkOverlapSeconds] = 1f;
        metadata[SpeechKeys.ChunkEnergyWindow] = 1600;
    }

    // The older canary prompt format (canary-1b) starts with the start-of-transcript token; canary2 with the start of context.
    private static bool IsCanary1(GgufMetadataView g) => Text(g, Canary + "tokenizer.prompt_format", "") == "canary";

    private static int StartId(GgufMetadataView g) => Int(g, Special + (IsCanary1(g) ? "startoftranscript_id" : "startofcontext_id"));

    private static int Int(GgufMetadataView g, string key)
        => g.All.TryGetValue(key, out var value) ? Convert.ToInt32(value, CultureInfo.InvariantCulture) : throw new InvalidDataException($"canary GGUF: missing '{key}'.");

    private static int Int(GgufMetadataView g, string key, int fallback)
        => g.All.TryGetValue(key, out var value) ? Convert.ToInt32(value, CultureInfo.InvariantCulture) : fallback;

    private static bool Bool(GgufMetadataView g, string key, bool fallback) => g.All.TryGetValue(key, out var value) && value is bool b ? b : fallback;

    private static string Text(GgufMetadataView g, string key, string fallback) => g.All.TryGetValue(key, out var value) && value is string text ? text : fallback;

    [GeneratedRegex(@"^dec\.layer\.(\d+)\.(.+)\.(weight|bias)$")]
    private static partial Regex DecoderLayer();

    private static readonly Dictionary<string, string> s_layerModules = new(StringComparer.Ordinal)
    {
        ["norm1"] = "attention_norm",
        ["self_attn.q"] = "attention.q",
        ["self_attn.k"] = "attention.k",
        ["self_attn.v"] = "attention.v",
        ["self_attn.o"] = "attention.o",
        ["norm2"] = "cross_attention_norm",
        ["cross_attn.q"] = "cross_attention.q",
        ["cross_attn.k"] = "cross_attention.k",
        ["cross_attn.v"] = "cross_attention.v",
        ["cross_attn.o"] = "cross_attention.o",
        ["norm3"] = "mlp_norm",
        ["ffn.up"] = "mlp.up",
        ["ffn.down"] = "mlp.down",
    };

    private static readonly Dictionary<string, string> s_modelTensors = new(StringComparer.Ordinal)
    {
        ["enc.proj.weight"] = "encoder.projection.weight",
        ["enc.proj.bias"] = "encoder.projection.bias",
        ["dec.embed.token.weight"] = "token_embedding.weight",
        ["dec.embed.pos_enc"] = "decoder.position_embedding.weight",
        ["dec.embed.norm.weight"] = "decoder.embedding_norm.weight",
        ["dec.embed.norm.bias"] = "decoder.embedding_norm.bias",
        ["dec.norm.weight"] = "decoder.output_norm.weight",
        ["dec.norm.bias"] = "decoder.output_norm.bias",
        ["dec.head.weight"] = "output.weight",
        ["dec.head.bias"] = "output.bias",
    };
}
