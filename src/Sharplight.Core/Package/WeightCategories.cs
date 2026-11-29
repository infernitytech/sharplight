using System.Text.RegularExpressions;

namespace Sharplight.Package;

/// <summary>
/// Maps canonical weight names (<c>layers.N.attention.v.weight</c>, <c>layers.N.mlp.experts.down.weight</c>, <c>lm_head.weight</c>, ...)
/// onto the categories llama.cpp's quantization mixes are written on (<see cref="WeightCategory"/>), and finds their layer.
/// </summary>
internal static partial class WeightCategories
{
    /// <summary>The category of the weight <paramref name="name"/>.</summary>
    public static WeightCategory Of(string name)
    {
        if (name is "lm_head.weight" or "output.weight")
        {
            return WeightCategory.Output;
        }

        if (name is "token_embedding.weight" or "per_layer_token_embedding.weight")
        {
            return WeightCategory.TokenEmbedding;
        }

        if (Attention().Match(name) is { Success: true } a)
        {
            return a.Groups[1].Value switch
            {
                "qkv" or "qkv_gate" => WeightCategory.AttentionQkv,
                "v" => WeightCategory.AttentionV,
                "k" => WeightCategory.AttentionK,
                "q" => WeightCategory.AttentionQ,
                _ => WeightCategory.AttentionOutput,
            };
        }

        if (!name.Contains("router", StringComparison.Ordinal) && Mlp().Match(name) is { Success: true } m)
        {
            return m.Groups[1].Value switch
            {
                "up" => WeightCategory.FfnUp,
                "down" => WeightCategory.FfnDown,
                _ => WeightCategory.FfnGate,
            };
        }

        return WeightCategory.Other;
    }

    /// <summary>The layer index of a <c>layers.N.</c> weight, or -1.</summary>
    public static int LayerOf(string name)
    {
        var m = Layer().Match(name);
        return m.Success ? int.Parse(m.Groups[1].ValueSpan, System.Globalization.CultureInfo.InvariantCulture) : -1;
    }

    /// <summary>
    /// Whether llama.cpp never quantizes a weight of this name (tensor_allows_quantization: MoE routers <c>ffn_gate_inp</c>, the
    /// shared-expert input gate, position and token-type embeddings, convolution kernels of state-space and short-convolution layers).
    /// </summary>
    public static bool NeverQuantized(string name)
        => name.Contains("router", StringComparison.Ordinal) || name.EndsWith(".input_gate.weight", StringComparison.Ordinal)
            || name is "position_embedding.weight" or "token_type_embedding.weight" || name.Contains("conv1d", StringComparison.Ordinal);

    [GeneratedRegex(@"(?:^|\.)(?:self_|cross_)?attention\.(qkv|qkv_gate|v|k|q|o)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex Attention();

    [GeneratedRegex(@"(?:^|\.)(?:mlp|moe)(?:\.(?:experts|shared|adjugate_experts|shared_sinks))?\.(up|gate|gate_up|down)\.weight$", RegexOptions.CultureInvariant)]
    private static partial Regex Mlp();

    [GeneratedRegex(@"(?:^|\.)layers\.(\d+)\.", RegexOptions.CultureInvariant)]
    private static partial Regex Layer();
}
