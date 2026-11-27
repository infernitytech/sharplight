using Sharplight.Graph;

namespace Sharplight.Architectures;

internal sealed partial class LatentDecoderGraphBuilder
{
    /// <summary>
    /// The per-layer inputs (PLE, Raon-1 nano) [T, L·P] from the token embeddings x [T, H] and the token ids:
    /// (RMSNorm_P(x · <c>per_layer.model_projection.weight</c>ᵀ) + sqrt(P) · <c>per_layer.embedding.weight</c>[token]) / sqrt(2), the norm
    /// (<c>per_layer.projection_norm.weight</c> [P]) over each layer's P values.
    /// </summary>
    private Value PerLayerInputs(GraphBuilder b, Value x, Value tokens)
    {
        int P = _hp.PerLayerSize;
        int L = _hp.LayerCount;
        var proj = b.Linear(x, "per_layer.model_projection.weight");
        proj = b.Reshape(b.RmsNorm(b.Reshape(proj, 0, L, P), b.Weight("per_layer.projection_norm.weight"), _hp.Eps), 0, (long)L * P);
        var rows = b.Scale(b.Gather(b.Weight("per_layer.embedding.weight"), tokens, "per_layer_tok"), MathF.Sqrt(P));
        return b.Scale(b.Add(proj, rows), 1f / MathF.Sqrt(2f), 0f, "per_layer_inputs");
    }

    /// <summary>
    /// Adds layer <paramref name="il"/>'s per-layer input to the residual x [T, N·H] (N streams, 1 without hyper-connections), when the model and the
    /// layer have one: every stream gets RMSNorm(<c>per_layer.projection.weight</c> · (gelu_tanh(<c>per_layer.gate.weight</c> · Σ_s X_s) ⊙ ple_il)) with
    /// <c>per_layer.norm.weight</c>. The gate reads the sum of the streams (importers fold the reference's 1/N of the mean into the gate).
    /// </summary>
    private Value AddPerLayerInput(GraphBuilder b, Value x, string p, int il, int streams)
    {
        if (_perLayer is null || il < 0 || !b.HasWeight(p + "per_layer.gate.weight"))
        {
            return x;
        }

        int hidden = _hp.HiddenSize;
        var sum = streams == 1 ? x : b.Reshape(b.Emit1("ReduceSum", [b.Permute(b.Reshape(x, 0, streams, hidden), 0, 2, 1)]), 0, hidden);
        var gated = b.Mul(b.Unary("GeluTanh", b.Linear(sum, p + "per_layer.gate.weight")),
            b.Slice(_perLayer, 1, (long)il * _hp.PerLayerSize, _hp.PerLayerSize));
        var delta = b.RmsNorm(b.Linear(gated, p + "per_layer.projection.weight"), b.Weight(p + "per_layer.norm.weight"), _hp.Eps, $"{p}per_layer_delta");
        if (streams == 1)
        {
            return b.Add(x, delta, $"{p}per_layer_out");
        }

        return b.Reshape(b.Add(b.Reshape(x, 0, streams, hidden), b.Reshape(delta, 0, 1, hidden), $"{p}per_layer_out"), 0, (long)streams * hidden);
    }

    /// <summary>
    /// Draft layer <paramref name="j"/> on x [T, H]. With hyper-connections (Raon-1 nano's MTP block) the input is copied to fresh streams, the layer
    /// runs hyper-connected and the streams are averaged again before the head's output norm.
    /// </summary>
    private Value DraftLayer(GraphBuilder b, Value x, int j, Value headIds, Func<Value, Value> rotate, Value? temperature)
    {
        string p = $"mtp.layers.{j}.";
        if (_hp.HyperConnections is not { } hc)
        {
            return Layer(b, x, p, -1, headIds, rotate, temperature);
        }

        var streams = StreamHyperConnections.Expand(b, x, hc.Streams);
        streams = HyperConnectedLayer(b, streams, p, -1, headIds, rotate, temperature, hc);
        return StreamHyperConnections.Mean(b, streams, hc.Streams, _hp.HiddenSize);
    }
}
