using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// ESMFold's folding trunk (the <c>esmfold.trunk.blocks.*</c> of transformers' <c>EsmFoldTriangularSelfAttentionBlock</c>) as a graph with static shapes for
/// one padded length P (#1870): the graph IR has one symbolic axis, so the pair state [L, L, C_z] only fits a graph at a fixed L. The residues are padded
/// to P and masked the way openfold masks them: the sequence and triangle attentions get a large negative bias on padded keys, the triangle
/// multiplications zero the projections of pairs with a padded residue, so the rows of the real residues are those of the unpadded trunk (the padded
/// rows hold finite values nobody reads). Inputs <see cref="SequenceInput"/> [P, C_s], <see cref="PairInput"/> [P·P, C_z], <see cref="KeyBiasInput"/> [P]
/// (0 or <see cref="PaddedKeyBias"/>) and <see cref="PairMaskInput"/> [P·P, 1] (1 for a pair of real residues, else 0); outputs the states after all
/// blocks as <see cref="SequenceOutput"/> and <see cref="PairOutput"/>. The host side is <c>Sharplight.Bio.EsmFold</c>; this is its arithmetic
/// (<c>FoldingTrunkBlock</c>, <c>TriangleMultiplication</c>, <c>TriangleAttention</c>, <c>FoldingResidualMlp</c>) in graph ops.
/// </summary>
internal static class FoldingTrunkGraph
{
    /// <summary>The graph's name.</summary>
    public const string GraphName = "folding_trunk";

    /// <summary>The sequence state input [P, C_s].</summary>
    public const string SequenceInput = "s";

    /// <summary>The pair state input [P·P, C_z].</summary>
    public const string PairInput = "z";

    /// <summary>The additive key bias [P]: 0 for a residue, <see cref="PaddedKeyBias"/> for padding.</summary>
    public const string KeyBiasInput = "key_bias";

    /// <summary>The pair mask [P·P, 1]: 1 where both residues are real, else 0.</summary>
    public const string PairMaskInput = "pair_mask";

    /// <summary>The sequence state output [P, C_s].</summary>
    public const string SequenceOutput = "s_out";

    /// <summary>The pair state output [P·P, C_z].</summary>
    public const string PairOutput = "z_out";

    /// <summary>The key bias of a padded residue: exp of it underflows to 0 and it stays finite in f16.</summary>
    public const float PaddedKeyBias = -30000f;

    /// <summary>Attention logits per chunk of the triangle attentions at most (f32 values; the rows i are chunked beyond).</summary>
    private const long LogitsPerChunk = 1L << 27;

    private const float NormEps = 1e-5f;

    /// <summary>Builds the trunk for <paramref name="length"/> (padded) residues.</summary>
    /// <param name="weights">Resolves the model's weights (transformers' names under <see cref="ProteinFoldingHead.Prefix"/>).</param>
    /// <param name="length">P, the padded length.</param>
    /// <param name="blocks">Trunk blocks.</param>
    /// <param name="sequenceHeadWidth">Channels per head of the sequence attention.</param>
    /// <param name="pairHeadWidth">Channels per head of the triangle attentions.</param>
    /// <exception cref="KeyNotFoundException">A weight is missing.</exception>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, int length, int blocks, int sequenceHeadWidth, int pairHeadWidth)
    {
        var b = new GraphBuilder(GraphName, weights);
        string trunk = ProteinFoldingHead.Prefix + "trunk.blocks.";
        long cs = b.Weight(trunk + "0.layernorm_1.weight").Shape[0].Fixed;
        long cz = b.Weight(trunk + "0.mlp_pair.mlp.0.weight").Shape[0].Fixed;
        long p = length;
        var s = b.Input(SequenceInput, InputRole.Other, DataType.F32, new Shape(p, cs));
        var z = b.Input(PairInput, InputRole.Other, DataType.F32, new Shape(p * p, cz));
        var keyBias = b.Input(KeyBiasInput, InputRole.Other, DataType.F32, new Shape(p));
        var pairMask = b.Input(PairMaskInput, InputRole.Other, DataType.F32, new Shape(p * p, 1));
        var trunkBlocks = new Trunk(b, p, cs, cz, sequenceHeadWidth, pairHeadWidth, keyBias, pairMask);
        for (int block = 0; block < blocks; block++)
        {
            using var group = b.Group($"fold{block}");
            (s, z) = trunkBlocks.Block(s, z, trunk + block);
        }

        b.Output(SequenceOutput, s);
        b.Output(PairOutput, z);
        return b.Build();
    }

    // One trunk at one padded length; the methods follow the host classes.
    private sealed class Trunk(GraphBuilder b, long p, long cs, long cz, int sequenceHeadWidth, int pairHeadWidth, Value keyBias, Value pairMask)
    {
        public (Value S, Value Z) Block(Value s, Value z, string m)
        {
            s = UpdateSequence(s, z, m);
            z = b.Add(z, SequenceToPair(s, m));
            z = b.Add(z, TriangleMultiplication(z, m + ".tri_mul_out", outgoing: true));
            z = b.Add(z, TriangleMultiplication(z, m + ".tri_mul_in", outgoing: false));
            z = b.Add(z, TriangleAttention(z, m + ".tri_att_start", starting: true));
            z = b.Add(z, TriangleAttention(z, m + ".tri_att_end", starting: false));
            z = b.Add(z, ResidualMlp(z, m + ".mlp_pair"));
            return (s, z);
        }

        private Value Norm(Value x, string module) => b.LayerNormModule(x, module, NormEps);

        // s += o_proj(σ(g_proj(y)) ⊙ attention(y, bias)), y = LayerNorm(s); then the sequence MLP (FoldingTrunkBlock.UpdateSequence).
        private Value UpdateSequence(Value s, Value z, string m)
        {
            long d = sequenceHeadWidth;
            long heads = cs / d;
            var bias = b.LinearModule(Norm(z, m + ".pair_to_sequence.layernorm"), m + ".pair_to_sequence.linear");    // [i·j, h]
            bias = b.Contiguous(b.Permute(b.Reshape(bias, p, p, heads), 2, 0, 1));                                      // [h, i, j]
            bias = b.Add(bias, keyBias);
            var y = Norm(s, m + ".layernorm_1");
            var qkv = b.Reshape(b.LinearModule(y, m + ".seq_attention.proj"), p, heads, 3 * d);                         // per head q | k | v
            Value Part(int index) => b.Contiguous(b.Permute(b.Slice(qkv, 2, index * d, d), 1, 0, 2));                  // [h, n, d]
            var logits = b.Emit1("BatchMatMul", [Part(0), Part(1)], Attributes.From(("trans_b", true), ("alpha", 1f / MathF.Sqrt(d))));
            var probs = b.Emit1("Softmax", [b.Add(logits, bias)]);
            var o = b.Emit1("BatchMatMul", [probs, Part(2)]);                                                            // [h, n, d]
            o = b.Reshape(b.Contiguous(b.Permute(o, 1, 0, 2)), p, cs);
            o = b.Mul(o, b.Sigmoid(b.LinearModule(y, m + ".seq_attention.g_proj")));
            s = b.Add(s, b.LinearModule(o, m + ".seq_attention.o_proj"));
            return b.Add(s, ResidualMlp(s, m + ".mlp_seq"));
        }

        // z[i, j] += o_proj(cat(q[j] ⊙ k[i], q[j] − k[i])) with q, k the halves of proj(LayerNorm(s)).
        private Value SequenceToPair(Value s, string m)
        {
            var projected = b.LinearModule(Norm(s, m + ".sequence_to_pair.layernorm"), m + ".sequence_to_pair.proj");
            long inner = projected.Shape[1].Fixed / 2;
            var q = b.Reshape(b.Contiguous(b.Slice(projected, 1, 0, inner)), 1, p, inner);
            var k = b.Reshape(b.Contiguous(b.Slice(projected, 1, inner, inner)), p, 1, inner);
            var features = b.Reshape(b.Concat(2, b.Mul(q, k), b.Sub(q, k)), p * p, 2 * inner);
            return b.LinearModule(features, m + ".sequence_to_pair.o_proj");
        }

        // σ(g(zₙ)) ⊙ linear_z(LayerNorm(p)), p the per-channel triangle products (TriangleMultiplication).
        private Value TriangleMultiplication(Value z, string m, bool outgoing)
        {
            var normed = Norm(z, m + ".layer_norm_in");
            Value Gated(string name)
                => b.Mul(b.Mul(b.Sigmoid(b.LinearModule(normed, $"{m}.linear_{name}_g")), b.LinearModule(normed, $"{m}.linear_{name}_p")), pairMask);
            var a = b.Reshape(Gated("a"), p, p, cz);
            var c = b.Reshape(Gated("b"), p, p, cz);
            // Outgoing p[i, j] = Σₖ a[i, k] b[j, k]: [C, i, k] · [C, j, k]ᵀ. Incoming p[i, j] = Σₖ a[k, i] b[k, j]: [C, i, k] · [C, k, j] with the
            // operands' first two axes swapped.
            var left = b.Contiguous(outgoing ? b.Permute(a, 2, 0, 1) : b.Permute(a, 2, 1, 0));
            var right = b.Contiguous(b.Permute(c, 2, 0, 1));
            var products = b.Emit1("BatchMatMul", [left, right], Attributes.From(("trans_b", outgoing)));               // [C, i, j]
            var rows = b.Reshape(b.Contiguous(b.Permute(products, 1, 2, 0)), p * p, cz);
            var update = b.LinearModule(Norm(rows, m + ".layer_norm_out"), m + ".linear_z");
            return b.Mul(update, b.Sigmoid(b.LinearModule(normed, m + ".linear_g")));
        }

        // Gated attention of every row i of x = LayerNorm(z) over its columns with the bias linear(x)[j, k, h] (TriangleAttention); around the ending
        // node on the transpose of z, the update transposed back.
        private Value TriangleAttention(Value z, string m, bool starting)
        {
            long d = pairHeadWidth;
            var input = starting ? z : Transpose(z);
            var x = Norm(input, m + ".layer_norm");
            var bias = b.LinearModule(x, m + ".linear");
            long heads = bias.Shape[1].Fixed;
            bias = b.Add(b.Contiguous(b.Permute(b.Reshape(bias, p, p, heads), 2, 0, 1)), keyBias);                      // [h, j, k]
            Value Heads(string name) => b.Permute(b.Reshape(b.LinearModule(x, m + ".mha." + name), p, p, heads, d), 0, 2, 1, 3); // [i, h, j, d]
            var q = Heads("linear_q");
            var k = Heads("linear_k");
            var v = Heads("linear_v");
            long rows = Math.Max(1, Math.Min(p, LogitsPerChunk / (heads * p * p)));
            var parts = new List<Value>();
            Value? previous = null;
            for (long r0 = 0; r0 < p; r0 += rows)
            {
                long count = Math.Min(rows, p - r0);
                Value Rows(Value t) => count == p ? t : b.Slice(t, 0, r0, count);
                var qc = Rows(q);
                if (previous is not null)
                {
                    // Chunks one after the other, so only one chunk's logits are alive.
                    qc = b.After(qc, previous);
                }

                var logits = b.Emit1("BatchMatMul", [qc, Rows(k)], Attributes.From(("trans_b", true), ("alpha", 1f / MathF.Sqrt(d))));
                var probs = b.Emit1("Softmax", [b.Add(logits, bias)]);
                previous = b.Emit1("BatchMatMul", [probs, Rows(v)]);                                                    // [i, h, j, d]
                parts.Add(previous);
            }

            var o = parts.Count == 1 ? parts[0] : b.Concat(0, [.. parts]);
            o = b.Reshape(b.Contiguous(b.Permute(o, 0, 2, 1, 3)), p * p, heads * d);
            o = b.Mul(o, b.Sigmoid(b.LinearModule(x, m + ".mha.linear_g")));
            var update = b.LinearModule(o, m + ".mha.linear_o");
            return starting ? update : Transpose(update);
        }

        // [i, j, C] → [j, i, C] as rows [P·P, C].
        private Value Transpose(Value rows)
        {
            long c = rows.Shape[1].Fixed;
            return b.Reshape(b.Contiguous(b.Permute(b.Reshape(rows, p, p, c), 1, 0, 2)), p * p, c);
        }

        // Linear(ReLU(Linear(LayerNorm(x)))) (FoldingResidualMlp without the residual).
        private Value ResidualMlp(Value x, string m)
            => b.LinearModule(b.Unary("Relu", b.LinearModule(Norm(x, m + ".mlp.0"), m + ".mlp.1")), m + ".mlp.3");
    }
}
