using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// Gated hyper-connections: the residual stream is widened to <c>streams</c> copies of the hidden state ([T, streams·H],
/// stream-major) and every block reads a gated mix of the streams and writes its output back into each stream with a
/// per-stream weight. Replaces the pre-block norms and the plain residual add.
/// </summary>
/// <remarks>
/// Weights below a mixer prefix: <c>norm.weight</c> [streams·H] (RMS norm per stream, multiplied directly),
/// <c>down.weight</c> [rank, streams·H], <c>up.weight</c> [streams·H, rank] and, for block mixers,
/// <c>inject.weight</c> [streams, streams·H]. With Xn the per-stream normalized residual:
/// mix = mean over streams of sigmoid(up(silu(down(Xn) / streams))) ⊙ Xn; inject = 2·sigmoid(inject(Xn) / streams);
/// after the block X += inject_s · y for every stream s.
/// </remarks>
internal static class HyperConnections
{
    /// <summary>
    /// Decode-graph output with the residual streams [T, streams·H] after the last layer, before the final mixer: what a
    /// hyper-connected MTP head reads as the target's hidden state (<see cref="Models.WellKnown.DraftHiddenSource"/>).
    /// </summary>
    public const string StreamsOutput = "hidden_streams";

    /// <summary>Widens the embeddings [T, H] to the residual streams [T, streams·H] (every stream starts as a copy).</summary>
    public static Value Expand(GraphBuilder b, Value x, int streams) =>
        b.Emit1("Tile", [x], Attributes.From(("repeats", new long[] { 1, streams })), "hc_expand");

    /// <summary>RMS-normalizes every stream of x [T, streams·H] and applies the weight [streams·H]; returns [T, streams, H].</summary>
    public static Value StreamNorm(GraphBuilder b, Value x, Value weight, int streams, int hidden, float eps) =>
        b.Mul(b.RmsNorm(b.Reshape(x, 0, streams, hidden), null, eps), b.Reshape(weight, streams, hidden));

    /// <summary>
    /// The block input mixed from the streams [T, H] and, when the mixer has an <c>inject.weight</c>, the per-stream output
    /// weights [T, streams, 1] for <see cref="Inject"/>.
    /// </summary>
    public static (Value Mixed, Value? Inject) Mix(GraphBuilder b, Value x, string prefix, int streams, int hidden, float eps)
    {
        var xn = StreamNorm(b, x, b.Weight(prefix + "norm.weight"), streams, hidden, eps);
        var flat = b.Reshape(xn, 0, (long)streams * hidden);
        var low = b.Silu(b.Scale(b.Linear(flat, prefix + "down.weight"), 1f / streams));
        var gate = b.Sigmoid(b.Linear(low, prefix + "up.weight"));
        // Mean over the streams as a sum of per-stream column slices [T, H] (#2771): one elementwise chain of output shape [T, H], so the
        // GPU providers run it as one fused kernel reading gate and xn once, where Mul([T, streams, H]) + Permute + ReduceSum wrote and
        // read back the [T, streams, H] products (2 x 64 MB per mixer at 2,048 rows of Qwen4-35B-A3B).
        Value? sum = null;
        for (int s = 0; s < streams; s++)
        {
            var product = b.Mul(b.Slice(gate, 1, (long)s * hidden, hidden), b.Slice(flat, 1, (long)s * hidden, hidden));
            sum = sum is null ? product : b.Add(sum, product);
        }

        var mixed = b.Scale(sum!, 1f / streams, name: $"{prefix}mixed");
        if (b.TryWeight(prefix + "inject.weight") is null)
        {
            return (mixed, null);
        }

        var inject = b.Scale(b.Sigmoid(b.Scale(b.Linear(flat, prefix + "inject.weight"), 1f / streams)), 2f);
        return (mixed, b.Reshape(inject, 0, streams, 1));
    }

    /// <summary>Adds the block output y [T, H], weighted per stream by <paramref name="inject"/> [T, streams, 1], to every stream of x.</summary>
    public static Value Inject(GraphBuilder b, Value x, Value y, Value inject, int streams, int hidden, string? name = null)
    {
        // Product and sum in the [T, streams, H] shape (#2771): one elementwise chain, so the GPU providers fuse it into one kernel instead
        // of writing the [T, streams, H] products and reading them back for the Add over the flat streams.
        var spread = b.Mul(b.Reshape(y, 0, 1, hidden), inject);
        var sum = b.Add(b.Reshape(x, 0, streams, hidden), spread);
        return b.Emit1("Reshape", [sum], Attributes.From(("shape", new long[] { 0, (long)streams * hidden })), name);
    }
}
