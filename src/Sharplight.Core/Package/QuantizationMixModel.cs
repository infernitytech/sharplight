using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Package;

/// <summary>
/// The model facts llama.cpp's mix rules read (<c>quantize_state_impl</c> and the hyper-parameters), taken from a package's weight names,
/// shapes and source metadata: the layer count, how many <c>attention.v</c>-like weights there are and the rank of each, query heads per
/// key/value head, the expert count, whether the output head is tied to the embedding table, Falcon and 70B-class models.
/// </summary>
internal sealed partial class QuantizationMixModel
{
    private readonly Dictionary<string, int> _attentionVRank;
    private readonly HashSet<string> _deltaOutputs;

    private readonly Dictionary<string, int> _ffnDownRank;

    private QuantizationMixModel(Dictionary<string, int> attentionVRank, HashSet<string> deltaOutputs, Dictionary<string, int> ffnDownRank)
    {
        _attentionVRank = attentionVRank;
        _deltaOutputs = deltaOutputs;
        _ffnDownRank = ffnDownRank;
    }

    /// <summary>
    /// The position of an <c>ffn_down</c>-like weight among all of them in tensor order (llama.cpp's raw <c>i_ffn_down</c> counter, which
    /// the IQ1 / IQ2 mixes compare with <c>n_layer / 8</c>; a MoE layer with shared experts holds two).
    /// </summary>
    public int FfnDownIndex(string name) => _ffnDownRank.GetValueOrDefault(name);

    /// <summary>
    /// Layers (llama.cpp's <c>n_layer_all</c> = <c>block_count</c>): the trunk layers plus the NextN (MTP) layers the package keeps.
    /// </summary>
    public int Layers => TrunkLayers + MtpLayers;

    /// <summary>Trunk layers: one more than the highest <c>layers.N.</c> index.</summary>
    public int TrunkLayers { get; private init; }

    /// <summary>NextN (multi-token-prediction) layers: one more than the highest <c>mtp.layers.N.</c> index, 0 without them.</summary>
    public int MtpLayers { get; private init; }

    /// <summary>
    /// llama.cpp's block index of <paramref name="name"/> (<c>blk.N</c>): <c>layers.N.</c> is N, <c>mtp.layers.N.</c> is the trunk layer
    /// count plus N (GGUF converters append the NextN blocks after the trunk), else -1.
    /// </summary>
    public int LlamaLayer(string name) => LlamaLayer(name, TrunkLayers);

    private static int LlamaLayer(string name, int trunk)
        => LayerOf(name) is var layer and >= 0 ? layer : MtpLayerOf(name) is var mtp and >= 0 ? trunk + mtp : -1;

    /// <summary>The number of <c>attention.v</c>-like weights (<c>n_attention_wv</c>).</summary>
    public int AttentionVCount => _attentionVRank.Count;

    /// <summary>Query heads per key/value head (<c>n_gqa()</c>), 1 when unknown.</summary>
    public int Gqa { get; private init; }

    /// <summary>Routed experts (<c>n_expert</c>), 0 for dense models.</summary>
    public int Experts { get; private init; }

    /// <summary>Whether the package has no separate output head (<c>lm_head.weight</c>), so the embedding table is the head.</summary>
    public bool TiedEmbeddings { get; private init; }

    /// <summary>Falcon (llama.cpp keeps some of its weights at other types).</summary>
    public bool Falcon => Architecture == QuantizationArchitecture.Falcon;

    /// <summary>The source architecture, for llama.cpp's per-architecture rules.</summary>
    public QuantizationArchitecture Architecture { get; private init; }

    /// <summary>
    /// A 70B-class model (llama.cpp's <c>LLM_TYPE_70B</c>), here: 80 layers with grouped key/value heads. llama.cpp sets it per
    /// architecture: llama at 80 layers unless every query head has its own key/value head (then 65B), deci / olmo / qwen2 at 80, jais2 at
    /// 68. Packages keep no source architecture name (GGUF and Hugging Face imports both say <c>decoder</c>), so this covers the llama and
    /// qwen2 70B / 72B models (checked against llama-quantize on an 80-layer Llama-3-70B-shaped checkpoint, #308); an 80-layer model of
    /// another architecture with grouped heads would get the 70B rule where llama.cpp does not apply it.
    /// </summary>
    public bool Is70B => Layers == 80 && Gqa > 1;

    /// <summary>Whether an importance matrix is used (<c>has_imatrix</c>).</summary>
    public bool HasImportance { get; private init; }

    /// <summary>The position of an <c>attention.v</c>-like weight in layer order (<c>i_attention_wv</c>).</summary>
    public int AttentionVIndex(string name) => _attentionVRank.GetValueOrDefault(name);

    [GeneratedRegex(@"^layers\.(\d+)\.")]
    private static partial Regex LayerPrefix();

    /// <summary>The <c>layers.N.</c> index of <paramref name="name"/>, or -1.</summary>
    public static int LayerOf(string name)
    {
        var m = LayerPrefix().Match(name);
        return m.Success ? int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) : -1;
    }

    /// <summary>The <c>mtp.layers.N.</c> index of <paramref name="name"/>, or -1.</summary>
    public static int MtpLayerOf(string name) => name.StartsWith("mtp.layers.", StringComparison.Ordinal) ? LayerOf(name[4..]) : -1;

    /// <summary>The name after its <c>layers.N.</c> or <c>mtp.layers.N.</c> prefix, or <see langword="null"/> outside decoder blocks.</summary>
    private static string? BlockTail(string name)
    {
        string block = name.StartsWith("mtp.layers.", StringComparison.Ordinal) ? name[4..] : name;
        var m = LayerPrefix().Match(block);
        return m.Success ? block[m.Length..] : null;
    }

    /// <summary>
    /// llama.cpp's category of the weight <paramref name="name"/> of this model: <see cref="CategoryOf"/>, except that the output projection
    /// of a delta-attention layer with separate q / k / v (Kimi-Linear, GLM-5-Next, Raon-1: GGUF <c>attn_output</c>) is attention output,
    /// while the same canonical name in a Gated DeltaNet layer (Qwen3.5, GigaChat4: <c>ssm_out</c>) stays other.
    /// </summary>
    public WeightCategory Category(string name) => _deltaOutputs.Contains(name) ? WeightCategory.AttentionOutput : CategoryOf(name);

    /// <summary>llama.cpp's category of a canonical weight name.</summary>
    public static WeightCategory CategoryOf(string name)
    {
        if (name == "lm_head.weight")
        {
            return WeightCategory.Output;
        }

        if (name == "token_embedding.weight")
        {
            return WeightCategory.TokenEmbedding;
        }

        if (name.EndsWith("attention.qkv.weight", StringComparison.Ordinal) || name.EndsWith("attention.qkv_gate.weight", StringComparison.Ordinal))
        {
            return WeightCategory.AttentionQkv;
        }

        if (name.EndsWith("attention.v.weight", StringComparison.Ordinal))
        {
            return WeightCategory.AttentionV;
        }

        // llama.cpp matches "attn_k.weight" anywhere in the name, so the sparse indexer's key projection (GGUF indexer.attn_k, quantized
        // where the architecture does not exclude it: DeepSeek-V3.2, glm-dsa) is attention k too (#346).
        if (name.EndsWith("attention.k.weight", StringComparison.Ordinal) || name.EndsWith("attention.indexer.k.weight", StringComparison.Ordinal))
        {
            return WeightCategory.AttentionK;
        }

        if (name.EndsWith("attention.q.weight", StringComparison.Ordinal))
        {
            return WeightCategory.AttentionQ;
        }

        if (name.EndsWith("attention.o.weight", StringComparison.Ordinal))
        {
            return WeightCategory.AttentionOutput;
        }

        // A NextN block (mtp.layers.N.) is a GGUF blk.N like the trunk's: its mlp weights have the ffn categories.
        string rest = BlockTail(name) ?? name;
        if (rest == "attention.gate.weight")
        {
            // llama.cpp's attn_gate (the per-channel output gate); a linear-attention layer's output gate is ssm_g, category other.
            return WeightCategory.AttentionGate;
        }

        if (!(rest.StartsWith("mlp.", StringComparison.Ordinal) || rest.StartsWith("moe.", StringComparison.Ordinal)))
        {
            return WeightCategory.Other;
        }

        if (rest.Contains(".latent_", StringComparison.Ordinal))
        {
            return WeightCategory.FfnLatent;
        }

        if (rest.EndsWith(".up.weight", StringComparison.Ordinal))
        {
            return WeightCategory.FfnUp;
        }

        if (rest.EndsWith(".gate.weight", StringComparison.Ordinal) || rest.EndsWith(".gate_up.weight", StringComparison.Ordinal))
        {
            return WeightCategory.FfnGate;
        }

        return rest.EndsWith(".down.weight", StringComparison.Ordinal) ? WeightCategory.FfnDown : WeightCategory.Other;
    }

    /// <summary>Reads the facts of <paramref name="definition"/>.</summary>
    /// <param name="definition">The model.</param>
    /// <param name="hasImportance">Whether an importance matrix is used.</param>
    /// <param name="architecture">The source architecture (<see cref="ArchitectureOf"/>).</param>
    public static QuantizationMixModel Read(ModelDefinition definition, bool hasImportance, QuantizationArchitecture architecture)
    {
        int trunk = 0;
        int mtp = 0;
        foreach (var name in definition.Weights.Keys)
        {
            trunk = Math.Max(trunk, LayerOf(name) + 1);
            mtp = Math.Max(mtp, MtpLayerOf(name) + 1);
        }

        int experts = 0;
        var attentionV = new List<(int Layer, string Name)>();
        foreach (var w in definition.Weights.Values)
        {
            var category = CategoryOf(w.Name);
            if (category is WeightCategory.AttentionV or WeightCategory.AttentionQkv)
            {
                attentionV.Add((LlamaLayer(w.Name, trunk), w.Name));
            }

            if ((category is WeightCategory.FfnUp or WeightCategory.FfnGate or WeightCategory.FfnDown) && w.Name.Contains(".experts.", StringComparison.Ordinal)
                && w.Shape.Rank == 3 && !w.Shape[0].IsSymbolic)
            {
                experts = Math.Max(experts, (int)w.Shape[0].Fixed);
            }
        }

        var rank = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var (_, name) in attentionV.OrderBy(a => a.Layer).ThenBy(a => a.Name, StringComparer.Ordinal))
        {
            rank[name] = rank.Count;
        }

        // llama-quantize visits a block's tensors in name order; ffn_down < ffn_down_exps < ffn_down_shexp sorts like the canonical
        // mlp.down < mlp.experts.down < mlp.shared.down. NextN (mtp.layers.N) blocks follow the trunk as blk.<trunk + N>, here and in the
        // attention.v ranks above.
        var ffnDownRank = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var name in definition.Weights.Keys.Where(n => CategoryOf(n) == WeightCategory.FfnDown)
            .OrderBy(n => LlamaLayer(n, trunk)).ThenBy(n => n, StringComparer.Ordinal))
        {
            ffnDownRank[name] = ffnDownRank.Count;
        }

        var deltaOutputs = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in definition.Weights.Keys)
        {
            const string Q = "linear_attention.q.weight";
            if (name.EndsWith("." + Q, StringComparison.Ordinal) && name[..^Q.Length] + "linear_attention.out.weight" is var output
                && definition.Weights.ContainsKey(output))
            {
                deltaOutputs.Add(output);
            }
        }

        return new QuantizationMixModel(rank, deltaOutputs, ffnDownRank)
        {
            TrunkLayers = trunk,
            MtpLayers = mtp,
            Experts = experts,
            Gqa = ReadGqa(definition),
            TiedEmbeddings = !definition.Weights.ContainsKey("lm_head.weight"),
            Architecture = architecture,
            HasImportance = hasImportance,
        };
    }

    /// <summary>
    /// The architecture llama.cpp's quantizer would see for <paramref name="definition"/>: from the source format's architecture name
    /// (<see cref="CanonicalKeys.SourceArchitecture"/>: GGUF <c>general.architecture</c> or Hugging Face <c>model_type</c>), else from a
    /// canonical <c>falcon</c> architecture. Packages converted before the key existed get <see cref="QuantizationArchitecture.Other"/>
    /// (no per-architecture rule) unless <paramref name="overrideName"/> names one.
    /// </summary>
    /// <param name="definition">The model.</param>
    /// <param name="overrideName">A source architecture name that replaces the stored one, or <see langword="null"/>.</param>
    public static QuantizationArchitecture ArchitectureOf(ModelDefinition definition, string? overrideName = null)
    {
        string? name = overrideName
            ?? definition.SourceMetadata.GetValueOrDefault(CanonicalKeys.SourceArchitecture) as string
            ?? definition.Properties.GetValueOrDefault(CanonicalKeys.SourceArchitecture) as string;
        var recognised = Recognise(name);
        if (recognised == QuantizationArchitecture.Other
            && (string.Equals(definition.SourceMetadata.GetValueOrDefault(CanonicalKeys.Architecture) as string, "falcon", StringComparison.Ordinal)
                || string.Equals(definition.Architecture, "falcon", StringComparison.Ordinal)))
        {
            return QuantizationArchitecture.Falcon;
        }

        return recognised;
    }

    /// <summary>The architecture of a GGUF architecture or Hugging Face model type name (<c>-</c> and <c>_</c> alike, any case).</summary>
    public static QuantizationArchitecture Recognise(string? name) => name?.ToLowerInvariant().Replace('-', '_') switch
    {
        "falcon" => QuantizationArchitecture.Falcon,
        "glm5_next" or "glm5_next_text" => QuantizationArchitecture.Glm5Next,
        "raon1" or "raon1_mini" => QuantizationArchitecture.Raon1Mini,
        "muse_spark" => QuantizationArchitecture.MuseSpark,
        "kimi_k31" => QuantizationArchitecture.KimiK31,
        "xing4_0" => QuantizationArchitecture.Xing40,
        "metis16" => QuantizationArchitecture.Metis16,
        "hy_v4_flash" => QuantizationArchitecture.HyV4Flash,
        "limite" => QuantizationArchitecture.Limite,
        "inkling2" or "inkling2_text" or "inkling2_loop" or "inkling2_loop_text" => QuantizationArchitecture.Inkling2,
        "zaya1" or "zaya" => QuantizationArchitecture.Zaya1,
        "vllm_decision2" => QuantizationArchitecture.VllmDecision2,
        _ => QuantizationArchitecture.Other,
    };

    /// <summary>Whether the model's indexers are the <c>indexer.q_proj</c> / <c>k_proj</c> kind (see <see cref="QuantizationExclusions.Reason"/>).</summary>
    public static bool HasProjectionIndexer(ModelDefinition definition)
        => definition.Weights.Keys.Any(n => n.EndsWith(".attention.indexer.q.weight", StringComparison.Ordinal));

    /// <summary>
    /// Query heads per key/value head of the first layer: from the source metadata's <c>*.attention.head_count</c> /
    /// <c>*.attention.kv_head_count</c> (or <c>head_count_kv</c>) when present, else from the rows of <c>attention.q</c> / <c>attention.k</c>.
    /// </summary>
    private static int ReadGqa(ModelDefinition definition)
    {
        int? heads = null;
        int? kvHeads = null;
        foreach (var (key, value) in definition.SourceMetadata.Concat(definition.Properties))
        {
            if (key.EndsWith(".attention.head_count", StringComparison.Ordinal))
            {
                heads ??= First(value);
            }
            else if (key.EndsWith(".attention.kv_head_count", StringComparison.Ordinal) || key.EndsWith(".attention.head_count_kv", StringComparison.Ordinal))
            {
                kvHeads ??= First(value);
            }
        }

        if (heads is > 0 && kvHeads is > 0)
        {
            return heads.Value / kvHeads.Value;
        }

        if (heads is > 0 && kvHeads is null)
        {
            return 1;
        }

        int first = definition.Weights.Keys.Where(n => CategoryOf(n) == WeightCategory.AttentionK).Select(LayerOf).Where(l => l >= 0).DefaultIfEmpty(-1).Min();
        if (definition.Weights.TryGetValue($"layers.{first}.attention.q.weight", out var q)
            && definition.Weights.TryGetValue($"layers.{first}.attention.k.weight", out var k)
            && q.Shape.Rank == 2 && k.Shape.Rank == 2 && !q.Shape[0].IsSymbolic && !k.Shape[0].IsSymbolic && k.Shape[0].Fixed > 0)
        {
            return (int)Math.Max(1, q.Shape[0].Fixed / k.Shape[0].Fixed);
        }

        return 1;
    }

    private static int? First(object value) => value switch
    {
        int i => i,
        long l => (int)l,
        uint u => (int)u,
        int[] a when a.Length > 0 => a[0],
        long[] a when a.Length > 0 => (int)a[0],
        _ => null,
    };
}
