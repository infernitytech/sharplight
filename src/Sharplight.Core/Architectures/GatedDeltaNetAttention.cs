using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// Gated DeltaNet linear attention with one scalar decay per value head (Qwen3-Next's layout, GigaChat4's linear layers) as a token mixer of the
/// latent decoder. Per value head the state S [dk, dv] evolves as S = exp(g)·S + k ⊗ (v − Sᵀk)·β with g = A · softplus(α + dt_bias), and the
/// output Sᵀq / sqrt(dk) is RMS-normed per head, gated by an activation of z and scaled (one <c>GatedDeltaRule</c> per layer).
/// </summary>
/// <remarks>
/// Hyper-parameters (below the architecture prefix): <c>linear_attention.key_head_count</c> / <c>key_head_dim</c>,
/// <c>linear_attention.value_head_count</c> / <c>value_head_dim</c> (value heads a multiple of the key heads), <c>linear_attention.conv_kernel</c>,
/// <c>linear_attention.grouped_value_heads</c> (bool: value head h reads key head h / (value/key heads), default false: h mod key heads),
/// <c>linear_attention.gate_activation</c> ("silu", the default, or "sigmoid"), <c>linear_attention.output_scale</c> (factor on the gated norm,
/// default 1; GigaChat4's <c>linear_sigmoid_gate_scale</c>), <c>linear_attention.l2_eps</c> (epsilon of the q/k L2 norms, default 1e-6) and
/// <c>norm_eps</c> (epsilon of the output norm).
/// Weights below the layer prefix: <c>linear_attention.qkv.weight</c> [2·hk·dk + hv·dv, hidden] (all q rows, all k rows, all v rows),
/// <c>linear_attention.z.weight</c> [hv·dv, hidden], <c>linear_attention.beta.weight</c> / <c>linear_attention.alpha.weight</c> [hv, hidden],
/// <c>linear_attention.conv1d.weight</c> f32 [2·hk·dk + hv·dv, kernel] (short causal convolution of the qkv rows, SiLU after),
/// <c>linear_attention.a</c> f32 [hv] (A = −exp(A_log)), <c>linear_attention.dt_bias</c> f32 [hv], <c>linear_attention.norm.weight</c> [dv] and
/// <c>linear_attention.out.weight</c> [hidden, hv·dv].
/// </remarks>
internal sealed class GatedDeltaNetAttention
{
    private readonly int _keyHeads;
    private readonly int _keyDim;
    private readonly int _valueHeads;
    private readonly int _valueDim;
    private readonly int _kernel;
    private readonly bool _grouped;
    private readonly bool _sigmoidGate;
    private readonly float _outputScale;
    private readonly float _l2Eps;
    private readonly float _eps;

    /// <summary>Reads the <c>linear_attention.*</c> hyper-parameters of a source.</summary>
    /// <exception cref="InvalidDataException">The gate activation is unknown.</exception>
    public GatedDeltaNetAttention(ModelSource src)
    {
        _keyHeads = src.Arch("linear_attention.key_head_count", 0);
        _keyDim = src.Arch("linear_attention.key_head_dim", 0);
        _valueHeads = src.Arch("linear_attention.value_head_count", 0);
        _valueDim = src.Arch("linear_attention.value_head_dim", 0);
        _kernel = src.Arch("linear_attention.conv_kernel", 4);
        _grouped = src.Arch("linear_attention.grouped_value_heads", false);
        _sigmoidGate = src.Arch("linear_attention.gate_activation", "silu") switch
        {
            "silu" => false,
            "sigmoid" => true,
            var other => throw new InvalidDataException($"linear_attention.gate_activation '{other}' is not supported (silu, sigmoid)."),
        };
        _outputScale = src.Arch("linear_attention.output_scale", 1f);
        _l2Eps = src.Arch("linear_attention.l2_eps", 1e-6f);
        _eps = src.Arch("norm_eps", 1e-6f);
    }

    /// <summary>Whether the layer with weight prefix <paramref name="prefix"/> uses this mixer.</summary>
    public static bool IsPresent(Func<string, WeightInfo?> weight, string prefix)
        => weight(prefix + "linear_attention.qkv.weight") is not null && weight(prefix + "linear_attention.alpha.weight") is not null;

    /// <summary>
    /// Declares the convolution window (element type <paramref name="windowType"/>: <see cref="AdapterOptions.ConvWindowType"/>) and the recurrent
    /// state (<paramref name="stateType"/>: <see cref="AdapterOptions.RecurrentStateType"/>) of one layer.
    /// </summary>
    /// <exception cref="InvalidDataException">The head counts or sizes are missing or inconsistent.</exception>
    public (StateDefinition Conv, StateDefinition State) DefineStates(string group, DataType stateType, DataType windowType)
    {
        if (_keyHeads <= 0 || _keyDim <= 0 || _valueHeads <= 0 || _valueDim <= 0 || _valueHeads % _keyHeads != 0)
        {
            throw new InvalidDataException(
                "Gated DeltaNet layers need linear_attention.{key,value}_head_{count,dim}, with value heads a multiple of the key heads.");
        }

        return (RecurrentStates.ConvWindow(group, _kernel - 1, ConvChannels, windowType),
            RecurrentStates.Scan(group, _valueHeads, _valueDim, _keyDim, stateType));
    }

    private int ConvChannels => (2 * _keyHeads * _keyDim) + (_valueHeads * _valueDim);

    /// <summary>Emits the mixer of one layer on the normalized input <paramref name="h"/> [T, hidden]; returns [T, hidden].</summary>
    public Value Build(GraphBuilder b, Value h, string p, StateDefinition conv, StateDefinition state)
    {
        string w = p + "linear_attention.";
        int keyWidth = _keyHeads * _keyDim;
        var qkv = b.Linear(h, w + "qkv.weight");                                                                          // [T, 2·hk·dk + hv·dv]
        var z = b.Linear(h, w + "z.weight");                                                                              // [T, hv·dv]
        var beta = b.Sigmoid(b.Linear(h, w + "beta.weight"));                                                             // [T, hv]
        var alpha = b.Linear(h, w + "alpha.weight");                                                                      // [T, hv]
        var g = b.Mul(b.Softplus(b.Add(alpha, b.Weight(w + "dt_bias"))), b.Weight(w + "a"));                              // A = −exp(A_log)

        var convState = b.State(conv);
        var mixed = b.Emit("CausalConv1d", [qkv, b.Weight(w + "conv1d.weight"), convState], Attributes.From(("activation", "silu")), writes: [convState])[0];
        var q = b.L2Norm(b.Reshape(b.Slice(mixed, 1, 0, keyWidth), 0, _keyHeads, _keyDim), _l2Eps);
        var k = b.L2Norm(b.Reshape(b.Slice(mixed, 1, keyWidth, keyWidth), 0, _keyHeads, _keyDim), _l2Eps);
        var v = b.Reshape(b.Slice(mixed, 1, 2L * keyWidth, (long)_valueHeads * _valueDim), 0, _valueHeads, _valueDim);
        if (_grouped && _valueHeads != _keyHeads)
        {
            // Grouped value heads: repeat each q/k head in place so the recurrence sees one q/k head per value head (it reads tiled heads,
            // value head h → key head h mod key heads, natively).
            q = RepeatHeadsInPlace(b, q);
            k = RepeatHeadsInPlace(b, k);
        }

        var recurrent = b.State(state);
        var o = b.Emit("GatedDeltaRule", [q, k, v, g, beta, recurrent], Attributes.From(("scale", 1f / MathF.Sqrt(_keyDim))), $"{p}delta",
            writes: [recurrent])[0];
        var zh = b.Reshape(z, 0, _valueHeads, _valueDim);
        var gated = b.Mul(b.RmsNorm(o, b.Weight(w + "norm.weight"), _eps), _sigmoidGate ? b.Sigmoid(zh) : b.Silu(zh), $"{p}delta_gated");
        if (_outputScale != 1f)
        {
            gated = b.Scale(gated, _outputScale);
        }

        return b.Linear(b.Reshape(gated, 0, (long)_valueHeads * _valueDim), w + "out.weight", name: $"{p}delta_out");
    }

    // [T, hk, dk] → [T, hv, dk] with each key head repeated hv/hk times consecutively.
    private Value RepeatHeadsInPlace(GraphBuilder b, Value x)
    {
        var tiled = b.Emit1("Tile", [b.Reshape(x, 0, _keyHeads, 1, _keyDim)], Attributes.From(("repeats", new long[] { 1, 1, _valueHeads / _keyHeads, 1 })));
        return b.Reshape(tiled, 0, _valueHeads, _keyDim);
    }
}
