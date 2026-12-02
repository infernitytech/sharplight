using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's <c>qwen3tts</c> text model (<c>conversion/qwen3tts.py</c>, <c>Qwen3TTSTalkerModel</c>: the talker of Qwen3-TTS as a libllama model) → canonical
/// <c>qwen3_tts</c> (documented on <c>Qwen3TtsAdapter</c>). The talker's layers map as Qwen3's (<see cref="DecoderGgufMapping"/>; the interleaved M-RoPE sections
/// the file declares are dropped: every position of a text / codec stream is equal on all axes, so it is plain rope, as in the safetensors import). The converter
/// folds the text projection MLP into the text rows of <c>token_embd</c> and appends the codec embedding after them (one <c>&lt;|codec_N|&gt;</c> /
/// named control token per row): the text rows become <c>qwen3_tts.text_rows.weight</c> (the projected rows, which <c>Qwen3TtsSynthesizer</c> reads instead of
/// <c>text_embedding</c> + <c>text_projection</c>), the codec rows the talker's vocabulary <c>token_embedding.weight</c>; <c>output</c> is the codec head. The
/// codec's control ids, languages and speakers come from the control tokens' names (<c>&lt;|codec_bos|&gt;</c>, <c>&lt;|codec_language_english|&gt;</c>,
/// <c>&lt;|spk_ryan|&gt;</c>, ...), the text control ids from <c>&lt;tts_text_bos&gt;</c> / <c>&lt;tts_text_eod&gt;</c> / <c>&lt;tts_pad&gt;</c> and the sampling
/// defaults from <c>general.sampling.*</c>. The file has no dialect table (<c>spk_is_dialect</c>), so no speaker switches to a dialect. The code predictor, the codec
/// and the speaker encoder are in the gen projector (<see cref="Qwen3TtsGenGgufMapping"/>), loaded as the <c>mmproj</c> auxiliary source.
/// </summary>
internal sealed class Qwen3TtsGgufMapping : IGgufArchitectureMapping
{
    /// <summary>The canonical architecture id.</summary>
    public const string CanonicalArchitecture = "qwen3_tts";

    /// <summary>The canonical name of the projected text rows.</summary>
    public const string TextRows = CanonicalArchitecture + ".text_rows.weight";

    private const string Embedding = "token_embd.weight";
    private const string Head = "output.weight";
    private const string LanguagePrefix = "<|codec_language_";
    private const string SpeakerPrefix = "<|spk_";
    private const string TokenSuffix = "|>";

    // The 0.6B models' talker width: their CustomVoice release drops instructions (Qwen3TtsHfMapping's tts_model_size "0b6").
    private const int SmallTalkerWidth = 1024;

    private readonly DecoderGgufMapping _decoder = new();

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["qwen3tts"];

    /// <inheritdoc/>
    public string Architecture => CanonicalArchitecture;

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        var tokens = Tokens(g);
        if (g.Tensor(Embedding) is not { } embedding || tokens.Length == 0 || embedding.Shape[0].Fixed != tokens.Length)
        {
            yield return "The Qwen3-TTS GGUF needs token_embd with one row per token.";
            yield break;
        }

        if (g.Tensor(Head) is not { } head || head.Shape[0].Fixed >= tokens.Length)
        {
            yield return "The Qwen3-TTS GGUF needs the codec head 'output' (fewer rows than tokens).";
            yield break;
        }

        int textRows = tokens.Length - (int)head.Shape[0].Fixed;
        foreach (string name in new[] { "<|codec_0|>", "<|codec_bos|>", "<|codec_eos_token|>", "<|codec_pad|>", "<|codec_think|>", "<|codec_nothink|>", "<|codec_think_bos|>",
            "<|codec_think_eos|>" })
        {
            if (Array.IndexOf(tokens, name, textRows) < 0)
            {
                yield return $"The Qwen3-TTS GGUF lacks the codec token {name}: not a file of llama.cpp's qwen3tts converter.";
            }
        }

        foreach (string name in new[] { "<tts_text_bos>", "<tts_text_eod>", "<tts_pad>" })
        {
            if (Array.IndexOf(tokens, name, 0, textRows) < 0)
            {
                yield return $"The Qwen3-TTS GGUF lacks the text token {name}.";
            }
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        var md = new Dictionary<string, object>(_decoder.MapHyperParameters(g), StringComparer.Ordinal);
        var tokens = Tokens(g);
        int textRows = TextRowCount(g);
        int Text(string name) => Array.IndexOf(tokens, name, 0, textRows);
        int Codec(string name) => Array.IndexOf(tokens, name, textRows) - textRows;
        string a = Architecture + ".";
        md[a + "text_bos"] = Text("<tts_text_bos>");
        md[a + "text_eos"] = Text("<tts_text_eod>");
        md[a + "text_pad"] = Text("<tts_pad>");
        md[a + "codec_bos"] = Codec("<|codec_bos|>");
        md[a + "codec_eos"] = Codec("<|codec_eos_token|>");
        md[a + "codec_pad"] = Codec("<|codec_pad|>");
        md[a + "codec_think"] = Codec("<|codec_think|>");
        md[a + "codec_nothink"] = Codec("<|codec_nothink|>");
        md[a + "codec_think_bos"] = Codec("<|codec_think_bos|>");
        md[a + "codec_think_eos"] = Codec("<|codec_think_eos|>");
        var languages = Named(tokens, textRows, LanguagePrefix);
        md[a + "languages"] = languages.Select(l => l.Name).ToArray();
        md[a + "language_ids"] = languages.Select(l => l.Id).ToArray();
        var speakers = Named(tokens, textRows, SpeakerPrefix);
        md[a + "speakers"] = speakers.Select(s => s.Name).ToArray();
        md[a + "speaker_ids"] = speakers.Select(s => s.Id).ToArray();
        md[a + "speaker_dialects"] = speakers.Select(_ => "").ToArray();

        // CustomVoice reads instructions from 1.7B on, VoiceDesign always; a voice-cloning (Base) model has no speakers either, its gen projector (speaker
        // encoder) turns instructions off and interleaved text on when the pair is combined.
        md[a + "instructions"] = speakers.Count == 0 || g.Int("embedding_length") != SmallTalkerWidth;
        md[a + "interleaved_text"] = false;
        foreach (var (key, name) in new[] { ("temp", "temperature"), ("top_k", "top_k"), ("top_p", "top_p"), ("penalty_repeat", "repetition_penalty") })
        {
            if (g.All.GetValueOrDefault("general.sampling." + key) is { } value)
            {
                float v = Convert.ToSingle(value, CultureInfo.InvariantCulture);
                md[a + "sampling." + name] = v;
                if (name != "repetition_penalty")
                {
                    // The file has one set of sampling defaults; the releases' code predictor defaults (subtalker_*) equal the talker's.
                    md[a + "sampling.code_predictor." + name] = v;
                }
            }
        }

        return md;
    }

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g) => _decoder.MapWeightName(ggufName, g);

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
    {
        if (weight.Name == "token_embedding.weight")
        {
            int textRows = TextRowCount(g);
            return weight.RowSlice(weight.Name, textRows, weight.Shape[0].Fixed - textRows);
        }

        return _decoder.MapWeight(weight, g);
    }

    /// <inheritdoc/>
    public IEnumerable<WeightInfo> SyntheticWeights(GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        yield return g.Tensor(Embedding)!.ToWeightInfo().RowSlice(TextRows, 0, TextRowCount(g));
    }

    // The text rows: every token before the codec's (the codec head has one row per codec token).
    private static int TextRowCount(GgufMetadataView g) => Tokens(g).Length - (int)g.Tensor(Head)!.Shape[0].Fixed;

    // The codec tokens named <|{prefix}{name}|> with their codec ids, in id order.
    private static List<(string Name, int Id)> Named(string[] tokens, int textRows, string prefix)
    {
        var named = new List<(string, int)>();
        for (int i = textRows; i < tokens.Length; i++)
        {
            string token = tokens[i];
            if (token.StartsWith(prefix, StringComparison.Ordinal) && token.EndsWith(TokenSuffix, StringComparison.Ordinal) && token.Length > prefix.Length + TokenSuffix.Length)
            {
                named.Add((token[prefix.Length..^TokenSuffix.Length], i - textRows));
            }
        }

        return named;
    }

    private static string[] Tokens(GgufMetadataView g) => g.All.GetValueOrDefault("tokenizer.ggml.tokens") switch
    {
        string[] list => list,
        Array list => [.. list.Cast<object>().Select(t => Convert.ToString(t, CultureInfo.InvariantCulture) ?? "")],
        _ => [],
    };
}
