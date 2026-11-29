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

    private QuantizationMixModel(Dictionary<string, int> attentionVRank)
    {
        _attentionVRank = attentionVRank;
    }

    /// <summary>Layers (llama.cpp's <c>n_layer_all</c>): one more than the highest <c>layers.N.</c> index.</summary>
    public int Layers { get; private init; }

    /// <summary>The number of <c>attention.v</c>-like weights (<c>n_attention_wv</c>).</summary>
    public int AttentionVCount => _attentionVRank.Count;

    /// <summary>Query heads per key/value head (<c>n_gqa()</c>), 1 when unknown.</summary>
    public int Gqa { get; private init; }

    /// <summary>Routed experts (<c>n_expert</c>), 0 for dense models.</summary>
    public int Experts { get; private init; }

    /// <summary>Whether the package has no separate output head (<c>lm_head.weight</c>), so the embedding table is the head.</summary>
    public bool TiedEmbeddings { get; private init; }

    /// <summary>Falcon (llama.cpp keeps some of its weights at other types).</summary>
    public bool Falcon { get; private init; }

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

        if (name.EndsWith("attention.k.weight", StringComparison.Ordinal))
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

        int layer = LayerOf(name);
        string rest = layer >= 0 ? name[(name.IndexOf('.', 7) + 1)..] : name;
        if (!(rest.StartsWith("mlp.", StringComparison.Ordinal) || rest.StartsWith("moe.", StringComparison.Ordinal)))
        {
            return WeightCategory.Other;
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
    public static QuantizationMixModel Read(ModelDefinition definition, bool hasImportance)
    {
        int layers = 0;
        int experts = 0;
        var attentionV = new List<(int Layer, string Name)>();
        foreach (var w in definition.Weights.Values)
        {
            layers = Math.Max(layers, LayerOf(w.Name) + 1);
            var category = CategoryOf(w.Name);
            if (category is WeightCategory.AttentionV or WeightCategory.AttentionQkv)
            {
                attentionV.Add((LayerOf(w.Name), w.Name));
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

        string? sourceArchitecture = definition.SourceMetadata.GetValueOrDefault(CanonicalKeys.Architecture) as string;
        return new QuantizationMixModel(rank)
        {
            Layers = layers,
            Experts = experts,
            Gqa = ReadGqa(definition),
            TiedEmbeddings = !definition.Weights.ContainsKey("lm_head.weight"),
            Falcon = string.Equals(sourceArchitecture, "falcon", StringComparison.Ordinal) || string.Equals(definition.Architecture, "falcon", StringComparison.Ordinal),
            HasImportance = hasImportance,
        };
    }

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

        int first = definition.Weights.Keys.Where(n => CategoryOf(n) == WeightCategory.AttentionK).Select(LayerOf).DefaultIfEmpty(-1).Min();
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
