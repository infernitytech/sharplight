using Sharplight.Bio;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// One pass of ESMFold's folding trunk (the <c>esmfold.trunk.blocks.*</c> of transformers' <c>EsmFoldTriangularSelfAttentionBlock</c>) as a graph with
/// static shapes for one padded length P (#1870), with the pass's prologue and epilogue on the device too (#1920): the recycling (layer norms of the
/// previous pass's states, the distogram and relative-position embeddings) before the blocks, after them <c>trunk2sm_s</c> / <c>trunk2sm_z</c>, the
/// structure module's pair norm and its invariant point attention's pair bias (both constant over the structure blocks) and the pTM / aligned-error
/// head's per-pair expectations, and since #1951 the structure module's blocks themselves (<see cref="FoldingStructureGraph"/>), so the pair
/// representation never leaves the device and a pass outputs only atoms and the last structure state. The graph IR has one symbolic axis, so the
/// pair state [L, L, C_z] only fits a graph at a fixed L. The residues are padded to P and masked the way openfold masks them: the sequence and
/// triangle attentions get a large negative bias on padded keys, the triangle multiplications zero the projections of pairs with a padded residue,
/// so the rows of the real residues are those of the unpadded trunk (the padded rows hold finite values nobody reads).
/// <para>
/// Inputs: <see cref="SequenceBaseInput"/> [P, C_s] (the language model's state plus the residue embedding), the previous pass's raw states
/// <see cref="SequenceInput"/> [P, C_s] and <see cref="PairInput"/> [P·P, C_z] (zeros on the first pass), <see cref="DistogramInput"/> [P·P] i32
/// (recycling distogram bins of the previous pass's Cβ atoms, 0 on the first pass), <see cref="RelativePositionInput"/> [P·P] i32 (the position
/// embedding's row of every pair), <see cref="KeyBiasInput"/> [P] (0 or <see cref="PaddedKeyBias"/>), <see cref="PairMaskInput"/> [P·P, 1] (1 for a
/// pair of real residues, else 0), <see cref="AlignedErrorWeightsInput"/> [1, 64] (the pTM term of each aligned-error bin, which depends on L) and
/// the residue-type tables of the structure module <see cref="ResidueFramesInput"/> / <see cref="AtomGroupsInput"/> / <see cref="AtomPositionsInput"/>
/// (<see cref="FoldingStructureGraph.ResidueTables"/>). Outputs: the raw states <see cref="SequenceOutput"/> / <see cref="PairOutput"/> (recycled
/// into the next pass), the structure module's last <see cref="AtomsOutput"/> [P, 14·3] (Å) and <see cref="StructureStateOutput"/> [P, C_sm],
/// its inputs <see cref="StructureSingleOutput"/> [P, C_sm], <see cref="StructurePairOutput"/> [P·P, C_zm] (normed) and
/// <see cref="StructurePairBiasOutput"/> [P·P, H_ipa] (read by tests only) and <see cref="AlignedErrorOutput"/> [P·P, 2] (expected aligned error
/// in Å, pTM term). The host side is <c>Sharplight.Bio.EsmFold</c>; this is its
/// arithmetic (<c>FoldingTrunkBlock</c>, <c>TriangleMultiplication</c>, <c>TriangleAttention</c>, <c>FoldingResidualMlp</c>) in graph ops.
/// </para>
/// </summary>
internal static class FoldingTrunkGraph
{
    /// <summary>The graph's name.</summary>
    public const string GraphName = "folding_trunk";

    /// <summary>The pass's base sequence state [P, C_s] (language model state + residue embedding).</summary>
    public const string SequenceBaseInput = "s0";

    /// <summary>The previous pass's raw sequence state [P, C_s].</summary>
    public const string SequenceInput = "s";

    /// <summary>The previous pass's raw pair state [P·P, C_z].</summary>
    public const string PairInput = "z";

    /// <summary>The recycling distogram bins [P·P] i32.</summary>
    public const string DistogramInput = "distogram_bins";

    /// <summary>The relative-position embedding rows [P·P] i32.</summary>
    public const string RelativePositionInput = "relative_positions";

    /// <summary>The additive key bias [P]: 0 for a residue, <see cref="PaddedKeyBias"/> for padding.</summary>
    public const string KeyBiasInput = "key_bias";

    /// <summary>The pair mask [P·P, 1]: 1 where both residues are real, else 0.</summary>
    public const string PairMaskInput = "pair_mask";

    /// <summary>The pTM term of every aligned-error bin [1, <see cref="AlignedErrorBins"/>].</summary>
    public const string AlignedErrorWeightsInput = "aligned_error_weights";

    /// <summary>The default frames of every residue's rigid groups [P, 8, 3, 4].</summary>
    public const string ResidueFramesInput = "residue_frames";

    /// <summary>The rigid group of every atom14 slot, one-hot [P, 14, 8].</summary>
    public const string AtomGroupsInput = "atom_groups";

    /// <summary>The literature position of every atom14 slot (homogeneous, times its mask) [P, 14, 1, 4].</summary>
    public const string AtomPositionsInput = "atom_positions";

    /// <summary>The structure module's last atom14 positions [P, 14·3] (Å).</summary>
    public const string AtomsOutput = "atom14";

    /// <summary>The structure module's last state [P, C_sm] (read by the pLDDT head).</summary>
    public const string StructureStateOutput = "structure_state";

    /// <summary>The raw sequence state after the blocks [P, C_s].</summary>
    public const string SequenceOutput = "s_out";

    /// <summary>The raw pair state after the blocks [P·P, C_z].</summary>
    public const string PairOutput = "z_out";

    /// <summary><c>trunk2sm_s</c> of the sequence state [P, C_sm].</summary>
    public const string StructureSingleOutput = "structure_single";

    /// <summary>The structure module's normed pair representation, <c>layer_norm_z(trunk2sm_z(z))</c> [P·P, C_zm].</summary>
    public const string StructurePairOutput = "structure_pair";

    /// <summary>The invariant point attention's pair bias <c>linear_b</c> of <see cref="StructurePairOutput"/> [P·P, H_ipa].</summary>
    public const string StructurePairBiasOutput = "structure_pair_bias";

    /// <summary>Per pair: the expected aligned error (Å) and the pTM term [P·P, 2].</summary>
    public const string AlignedErrorOutput = "aligned_error";

    /// <summary>The key bias of a padded residue: exp of it underflows to 0 and it stays finite in f16.</summary>
    public const float PaddedKeyBias = -30000f;

    /// <summary>Bins of the aligned-error head.</summary>
    public const int AlignedErrorBins = 64;

    /// <summary>The upper edge of the aligned-error bins (Å).</summary>
    public const float AlignedErrorMaxBin = 31f;

    private const float NormEps = 1e-5f;

    /// <summary>The aligned-error bin centers 0.25, 0.75, ..., 31.75 Å (openfold's compute_predicted_aligned_error).</summary>
    public static float[] AlignedErrorCenters()
    {
        float step = AlignedErrorMaxBin / (AlignedErrorBins - 2);
        return [.. Enumerable.Range(0, AlignedErrorBins).Select(b => (b * step) + (step / 2))];
    }

    /// <summary>The pTM term 1 / (1 + (c / d0)²) of every bin center c for <paramref name="residues"/> residues (openfold's compute_tm).</summary>
    /// <param name="residues">L.</param>
    public static float[] PtmWeights(int residues)
    {
        double clipped = Math.Max(residues, 19);
        double d0 = (1.24 * Math.Pow(clipped - 15, 1.0 / 3)) - 1.8;
        return [.. AlignedErrorCenters().Select(c => (float)(1 / (1 + (c * c / (d0 * d0)))))];
    }

    /// <summary>The relative-position embedding row of pair (i, j): j − i clamped to ±<paramref name="bins"/>, shifted by bins + 1.</summary>
    /// <param name="i">The first residue.</param>
    /// <param name="j">The second residue.</param>
    /// <param name="bins">The position bins of the configuration.</param>
    public static int RelativePosition(int i, int j, int bins) => Math.Clamp(j - i, -bins, bins) + bins + 1;

    /// <summary>Builds one pass for <paramref name="length"/> (padded) residues.</summary>
    /// <param name="weights">Resolves the model's weights (transformers' names under <see cref="ProteinFoldingHead.Prefix"/>).</param>
    /// <param name="length">P, the padded length.</param>
    /// <param name="config">The folding hyper-parameters (trunk blocks, head widths, the structure module's).</param>
    /// <exception cref="KeyNotFoundException">A weight is missing.</exception>
    public static ComputeGraph Build(Func<string, WeightInfo?> weights, int length, EsmFoldConfig config)
    {
        var b = new GraphBuilder(GraphName, weights);
        const string head = ProteinFoldingHead.Prefix;
        string trunk = head + "trunk.blocks.";
        long cs = b.Weight(trunk + "0.layernorm_1.weight").Shape[0].Fixed;
        long cz = b.Weight(trunk + "0.mlp_pair.mlp.0.weight").Shape[0].Fixed;
        long p = length;
        var s0 = b.Input(SequenceBaseInput, InputRole.Other, DataType.F32, new Shape(p, cs));
        var previousS = b.Input(SequenceInput, InputRole.Other, DataType.F32, new Shape(p, cs));
        var previousZ = b.Input(PairInput, InputRole.Other, DataType.F32, new Shape(p * p, cz));
        var distogram = b.Input(DistogramInput, InputRole.Other, DataType.I32, new Shape(p * p));
        var positions = b.Input(RelativePositionInput, InputRole.Other, DataType.I32, new Shape(p * p));
        var keyBias = b.Input(KeyBiasInput, InputRole.Other, DataType.F32, new Shape(p));
        var pairMask = b.Input(PairMaskInput, InputRole.Other, DataType.F32, new Shape(p * p, 1));
        var ptmWeights = b.Input(AlignedErrorWeightsInput, InputRole.Other, DataType.F32, new Shape(1, AlignedErrorBins));
        const int groups = FoldingStructureGraph.Groups;
        const int atoms = FoldingStructureGraph.Atoms14;
        var frames = b.Input(ResidueFramesInput, InputRole.Other, DataType.F32, new Shape(p, groups, 3, 4));
        var atomGroups = b.Input(AtomGroupsInput, InputRole.Other, DataType.F32, new Shape(p, atoms, groups));
        var atomPositions = b.Input(AtomPositionsInput, InputRole.Other, DataType.F32, new Shape(p, atoms, 1, 4));

        Value s, z;
        using (b.Group("fold_recycle"))
        {
            // EsmFold.Run: s = recycle_s_norm(s') + s0, z = recycle_z_norm(z') + recycle_disto[bins] + positional[offset].
            s = b.Add(b.LayerNormModule(previousS, head + "trunk.recycle_s_norm", NormEps), s0);
            z = b.LayerNormModule(previousZ, head + "trunk.recycle_z_norm", NormEps);
            z = b.Add(z, b.Gather(b.Weight(head + "trunk.recycle_disto.weight"), distogram));
            z = b.Add(z, b.Gather(b.Weight(head + "trunk.pairwise_positional_embedding.embedding.weight"), positions));
        }

        var trunkBlocks = new Trunk(b, p, cs, cz, config.SequenceHeadWidth, config.PairwiseHeadWidth, keyBias, pairMask);
        for (int block = 0; block < config.Blocks; block++)
        {
            using var group = b.Group($"fold{block}");
            (s, z) = trunkBlocks.Block(s, z, trunk + block);
        }

        b.Output(SequenceOutput, s);
        b.Output(PairOutput, z);
        Value single, pair, pairBias;
        using (b.Group("fold_heads"))
        {
            single = b.LinearModule(s, head + "trunk.trunk2sm_s");
            b.Output(StructureSingleOutput, single);
            pair = b.LayerNormModule(b.LinearModule(z, head + "trunk.trunk2sm_z"), head + "trunk.structure_module.layer_norm_z", NormEps);
            b.Output(StructurePairOutput, pair);
            pairBias = b.LinearModule(pair, head + "trunk.structure_module.ipa.linear_b");
            b.Output(StructurePairBiasOutput, pairBias);
            var probabilities = b.Emit1("Softmax", [b.LinearModule(z, head + "ptm_head")]);                         // [P·P, 64]
            var centers = b.Constant("aligned_error_centers", new Shape(1, AlignedErrorBins), AlignedErrorCenters());
            var expected = b.Emit1("ReduceSum", [b.Mul(probabilities, centers)]);
            var term = b.Emit1("ReduceSum", [b.Mul(probabilities, ptmWeights)]);
            b.Output(AlignedErrorOutput, b.Concat(1, expected, term));
        }

        var (atom14, state) = FoldingStructureGraph.Build(b, head + "trunk.structure_module", config, p, single, pair, pairBias, keyBias, frames, atomGroups,
            atomPositions);
        b.Output(AtomsOutput, atom14);
        b.Output(StructureStateOutput, state);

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
            bias = b.Add(b.Contiguous(b.Permute(b.Reshape(bias, p, p, heads), 2, 0, 1)), keyBias);                      // [h, i, j]
            var y = Norm(s, m + ".layernorm_1");
            var qkv = b.Reshape(b.LinearModule(y, m + ".seq_attention.proj"), p, heads, 3 * d);                         // per head q | k | v
            Value Part(int index) => b.Slice(qkv, 2, index * d, d);                                                     // [n, h, d]
            var o = b.Reshape(Attention(Part(0), Part(1), Part(2), bias, d, p), p, cs);
            o = b.Mul(o, b.Sigmoid(b.LinearModule(y, m + ".seq_attention.g_proj")));
            s = b.Add(s, b.LinearModule(o, m + ".seq_attention.o_proj"));
            return b.Add(s, ResidualMlp(s, m + ".mlp_seq"));
        }

        // Attention of q / k / v [n·rows, h, d] within each of the n sequences of `rows` rows, with the per-head bias [h, rows, rows] shared by
        // all of them: the batched Attention op with a per-head mask (BatchedAttention.HasHeadMask), so the logits are never materialized (#1919).
        private Value Attention(Value q, Value k, Value v, Value bias, long d, long rows)
            => b.Emit1("Attention", [q, k, v, bias], Attributes.From(("scale", 1f / MathF.Sqrt(d)), ("causal", false),
                (BatchedAttention.RowsAttribute, rows), (BatchedAttention.KeysAttribute, rows)));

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
        // node on the transpose of z, the update transposed back. Row i is sequence i of the batched attention: q / k / v stay in the linears'
        // [i·j, h, d] rows and the bias [h, j, k] is shared by every row i.
        private Value TriangleAttention(Value z, string m, bool starting)
        {
            long d = pairHeadWidth;
            var input = starting ? z : Transpose(z);
            var x = Norm(input, m + ".layer_norm");
            var bias = b.LinearModule(x, m + ".linear");
            long heads = bias.Shape[1].Fixed;
            bias = b.Add(b.Contiguous(b.Permute(b.Reshape(bias, p, p, heads), 2, 0, 1)), keyBias);                      // [h, j, k]
            Value Heads(string name) => b.Reshape(b.LinearModule(x, m + ".mha." + name), p * p, heads, d);              // [i·j, h, d]
            var o = b.Reshape(Attention(Heads("linear_q"), Heads("linear_k"), Heads("linear_v"), bias, d, p), p * p, heads * d);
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
