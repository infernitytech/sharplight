using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's <c>pockettts</c> text model (HEAD's <c>conversion/pockettts.py</c>: Pocket TTS' flow language model transformer as a libllama model) → canonical
/// <c>pockettts</c> (documented on <c>PocketTtsAdapter</c>). The converter appends the learned input rows to the text table: <c>token_embd</c> holds the conditioner's
/// rows (the SentencePiece pieces and the padding row <c>&lt;|pad|&gt;</c>), then <c>&lt;|bos_before_voice|&gt;</c> (when the pack inserts it) and
/// <c>&lt;|audio_bos|&gt;</c>, the start latent <c>bos_emb</c> already through <c>input_linear</c>. They become <c>flow_lm.conditioner.embed.weight</c> (the
/// text rows), <c>flow_lm.bos_before_voice</c> and <c>flow_lm.bos_row</c>; the fused query / key / value projection stays split
/// (<c>self_attn.{q,k,v}_proj.weight</c>). The flow network, the end-of-speech head, the latent statistics, the Mimi decoder and the voices are in the gen
/// projector (<see cref="PocketTtsGenGgufMapping"/>), loaded as the <c>mmproj</c> auxiliary source.
/// </summary>
internal sealed partial class PocketTtsGgufMapping : IGgufArchitectureMapping
{
    /// <summary>The token of the learned row before a voice's frames.</summary>
    public const string BosBeforeVoiceToken = "<|bos_before_voice|>";

    /// <summary>The token of the start latent's row.</summary>
    public const string AudioBosToken = "<|audio_bos|>";

    private const string Embedding = "token_embd.weight";

    private static readonly Dictionary<string, string> s_layerTensors = new(StringComparer.Ordinal)
    {
        ["attn_norm.weight"] = "norm1.weight",
        ["attn_norm.bias"] = "norm1.bias",
        ["ffn_norm.weight"] = "norm2.weight",
        ["ffn_norm.bias"] = "norm2.bias",
        ["attn_q.weight"] = "self_attn.q_proj.weight",
        ["attn_k.weight"] = "self_attn.k_proj.weight",
        ["attn_v.weight"] = "self_attn.v_proj.weight",
        ["attn_output.weight"] = "self_attn.out_proj.weight",
        ["ffn_up.weight"] = "linear1.weight",
        ["ffn_down.weight"] = "linear2.weight",
    };

    /// <inheritdoc/>
    public IReadOnlyList<string> GgufArchitectures { get; } = ["pockettts"];

    /// <inheritdoc/>
    public string Architecture => "pockettts";

    /// <inheritdoc/>
    public IEnumerable<string> Validate(GgufMetadataView g)
    {
        var tokens = Tokens(g);
        if (g.Tensor(Embedding) is not { } embedding || tokens.Length == 0 || embedding.Shape[0].Fixed != tokens.Length)
        {
            yield return "The Pocket TTS GGUF needs token_embd with one row per token.";
        }
        else if (tokens[^1] != AudioBosToken)
        {
            yield return $"The Pocket TTS GGUF's last token is not {AudioBosToken} (the start latent's row): not a file of llama.cpp's pockettts converter.";
        }
    }

    /// <inheritdoc/>
    public IReadOnlyDictionary<string, object> MapHyperParameters(GgufMetadataView g)
    {
        string a = Architecture + ".";
        int hidden = g.Int("embedding_length");
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [a + "layer_count"] = g.Int("block_count"),
            [a + "hidden_size"] = hidden,
            [a + "attention.head_count"] = g.Int("attention.head_count", hidden / 64),
            [a + "intermediate_size"] = g.Int("feed_forward_length"),
            [a + "rope.base"] = g.Float("rope.freq_base", GgufMappingHelpers.DefaultRopeBase),
            [a + "text_rows"] = TextRows(g),
            [a + "insert_bos_before_voice"] = HasBosBeforeVoice(g),
        };
    }

    /// <inheritdoc/>
    public string? MapWeightName(string ggufName, GgufMetadataView g)
    {
        switch (ggufName)
        {
            case Embedding:
                return "flow_lm.conditioner.embed.weight";
            case "output_norm.weight":
            case "output_norm.bias":
                return "flow_lm.out_norm." + ggufName["output_norm.".Length..];
        }

        if (Layer().Match(ggufName) is { Success: true } m && s_layerTensors.TryGetValue(m.Groups[2].Value, out var rest))
        {
            return $"flow_lm.transformer.layers.{m.Groups[1].Value}.{rest}";
        }

        return null;
    }

    /// <inheritdoc/>
    public WeightInfo MapWeight(WeightInfo weight, GgufMetadataView g)
        => weight.Name == "flow_lm.conditioner.embed.weight" ? weight.RowSlice(weight.Name, 0, TextRows(g)) : weight;

    /// <inheritdoc/>
    public IEnumerable<WeightInfo> SyntheticWeights(GgufMetadataView g, IReadOnlyDictionary<string, WeightInfo> weights)
    {
        var table = g.Tensor(Embedding)!.ToWeightInfo();
        long rows = table.Shape[0].Fixed;
        var row = new Shape(table.Shape[1]);
        if (HasBosBeforeVoice(g))
        {
            yield return table.RowSlice("flow_lm.bos_before_voice", rows - 2, 1).As("flow_lm.bos_before_voice", row);
        }

        yield return table.RowSlice("flow_lm.bos_row", rows - 1, 1).As("flow_lm.bos_row", row);
    }

    // The conditioner's rows: every token but the learned rows after them.
    private static int TextRows(GgufMetadataView g) => Tokens(g).Length - (HasBosBeforeVoice(g) ? 2 : 1);

    private static bool HasBosBeforeVoice(GgufMetadataView g)
    {
        var tokens = Tokens(g);
        return tokens.Length >= 2 && tokens[^2] == BosBeforeVoiceToken;
    }

    private static string[] Tokens(GgufMetadataView g) => g.All.GetValueOrDefault("tokenizer.ggml.tokens") switch
    {
        string[] list => list,
        Array list => [.. list.Cast<object>().Select(t => Convert.ToString(t, CultureInfo.InvariantCulture) ?? "")],
        _ => [],
    };

    [GeneratedRegex(@"^blk\.(\d+)\.(.+)$", RegexOptions.CultureInvariant)]
    private static partial Regex Layer();
}
