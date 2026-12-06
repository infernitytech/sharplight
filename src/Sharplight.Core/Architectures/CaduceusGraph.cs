using System.Runtime.InteropServices;
using Sharplight.Embeddings;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="WellKnown.PredictMaskedGraph"/> of a Caduceus DNA language model (<see cref="CaduceusAdapter"/>): packed sequences through a stack of
/// pre-norm BiMamba blocks, the final RMS norm and the masked-LM head tied to the token embeddings.
/// </summary>
/// <remarks>
/// <para>
/// A BiMamba mixer runs a Mamba-1 mixer forward and a second one over the reversed sequence (<c>ssm_rev.*</c>; the input and output projections are
/// shared), reverses its output back and adds the two (or multiplies them, strategy <c>ew_multiply</c>). A block is <c>x + BiMamba(rmsnorm(x))</c>
/// (Mamba's fused add + norm, rearranged). Packed sequences are reversed by a row gather: row t of a sequence starting at row s with n rows reads
/// row <c>2s + n − 1 − t</c>, i.e. <c>s + n − 1 − position</c>, computed from the <see cref="InputRole.RowSpans"/> and position inputs. The Mamba
/// convolutions and scans run in their multi-sequence form with one run per sequence (<see cref="InputRole.SequenceRuns"/>, filled by
/// <see cref="PackedBatchRunner"/>), so every sequence starts from a zero state.
/// </para>
/// <para>
/// Reverse-complement parameter sharing (RCPS, <c>caduceus.rcps</c>): the hidden state has two halves of the model width; the second half carries
/// the reverse complement strand with its rows and channels flipped (F = rows and channels reversed). The authors' RCPS block (fused add + norm)
/// rearranges into two streams P (the second half, as the forward mixer reads it) and Q (the first half, flipped): with
/// <c>G(x) = x + BiMamba(rmsnorm(x))</c>, a layer is <c>P' = F(G(Q)), Q' = F(G(P))</c>, starting from <c>P = F(E[rc(ids)])</c> (rc = reverse and
/// complement the ids) and <c>Q = F(E[ids])</c>. The output is <c>[rmsnorm(F(Q)), F(rmsnorm(F(P)))]</c> (twice the model width) and the logits
/// <c>h₁·Eᵀ + (C(h₂)·Eᵀ)[:, complement]</c> (C = channels reversed): the RCPS LM head with the complemented rows of the tied embeddings. Each of
/// the two streams alternates between P and Q, so its scans run strictly one after another and the two streams (forward and reverse mixers) use
/// one set of recurrent states each across the layers.
/// </para>
/// </remarks>
internal static class CaduceusGraph
{
    /// <summary>Name of the <see cref="InputRole.SequenceRuns"/> input [B, 4]: (sequence, first row, rows, 0) per packed sequence.</summary>
    public const string RunsInput = "sequence_runs";

    /// <summary>Builds the graph; <paramref name="states"/> receives the recurrent states it uses (one set per stream and direction).</summary>
    public static ComputeGraph Build(ModelSource src, CaduceusParameters p, out IReadOnlyList<StateDefinition> states)
    {
        var definitions = new List<StateDefinition>();
        var b = new GraphBuilder(WellKnown.PredictMaskedGraph, src.Weight);
        var mamba = new Mamba1Layer(src, p.NormEps);
        var inp = PackedSequences.Declare(b, tokenTypes: false);
        var runs = b.Input(RunsInput, InputRole.SequenceRuns, DataType.I32, new Shape(Dim.Sym(WellKnown.SequenceSymbol), Dim.Of(4)));
        int streams = p.ReverseComplement ? 2 : 1;
        var streamStates = new (Value Conv, Value Scan, Value? ReverseConv, Value? ReverseScan)[streams];
        for (int s = 0; s < streams; s++)
        {
            var forward = mamba.DefinePackedStates(src, $"stream{s}.forward", "layers.0.ssm.", TextEmbedderClient.MaxBatchSequences);
            var reverse = p.Bidirectional ? mamba.DefinePackedStates(src, $"stream{s}.reverse", "layers.0.ssm_rev.", TextEmbedderClient.MaxBatchSequences) : default;
            streamStates[s] = (b.State(forward.Conv), b.State(forward.Scan), p.Bidirectional ? b.State(reverse.Conv) : null, p.Bidirectional ? b.State(reverse.Scan) : null);
            definitions.AddRange(p.Bidirectional ? [forward.Conv, forward.Scan, reverse.Conv, reverse.Scan] : [forward.Conv, forward.Scan]);
        }

        states = definitions;

        Value reversedRows;
        Value channels;
        Value? complement = null;
        Value[] x;
        using (b.Group("input"))
        {
            // Row t of a sequence (first row s, n rows, position t - s) reads row s + n - 1 - position.
            var start = b.Slice(inp.RowSpans, 1, 0, 1);
            var count = b.Slice(inp.RowSpans, 1, 1, 1);
            var one = b.Constant("one", DataType.I32, new Shape(1), BitConverter.GetBytes(1));
            reversedRows = b.Reshape(b.Sub(b.Sub(b.Add(start, count), inp.Positions), one), 0);
            int[] reversedChannels = [.. Enumerable.Range(0, p.HiddenSize).Reverse()];
            channels = b.Constant("reversed_channels", DataType.I32, new Shape(p.HiddenSize), MemoryMarshal.AsBytes(reversedChannels.AsSpan()).ToArray());
            var embeddings = b.Gather(b.Weight("token_embedding.weight"), inp.Tokens, "inp_embd");
            if (p.ReverseComplement)
            {
                complement = b.Constant("complement", DataType.I32, new Shape(p.ComplementMap.Length), MemoryMarshal.AsBytes(p.ComplementMap.AsSpan()).ToArray());
                var complemented = b.Emit1("GatherAxis", [complement, inp.Tokens], Attributes.From(("axis", 0L)));
                // P = F(E[rc(ids)]) = C(E[complement[ids]]) (F reverses the rows back); Q = F(E[ids]).
                x = [Channels(b, b.Gather(b.Weight("token_embedding.weight"), complemented, "inp_embd_rc"), channels), Flip(b, embeddings, reversedRows, channels)];
            }
            else
            {
                x = [embeddings];
            }
        }

        // lineage[i]: the stream (state set) that computed x[i]; with RCPS P and Q swap places every layer.
        int[] lineage = [.. Enumerable.Range(0, streams)];
        for (int il = 0; il < p.LayerCount; il++)
        {
            using var _ = b.Group($"layers.{il}");
            string prefix = $"layers.{il}.";
            if (p.ReverseComplement)
            {
                var newP = Flip(b, Block(b, mamba, p, prefix, x[1], streamStates[lineage[1]], runs, reversedRows), reversedRows, channels);
                var newQ = Flip(b, Block(b, mamba, p, prefix, x[0], streamStates[lineage[0]], runs, reversedRows), reversedRows, channels);
                x = [newP, newQ];
                lineage = [lineage[1], lineage[0]];
            }
            else
            {
                x = [Block(b, mamba, p, prefix, x[0], streamStates[0], runs, reversedRows)];
            }
        }

        using (b.Group("output"))
        {
            var table = b.Weight("token_embedding.weight");
            Value hidden;
            Value logits;
            if (p.ReverseComplement)
            {
                var first = b.RmsNorm(Flip(b, x[1], reversedRows, channels), b.Weight("output_norm.weight"), p.NormEps, "output_norm_fwd");
                var normedP = b.RmsNorm(Flip(b, x[0], reversedRows, channels), b.Weight("output_norm.weight"), p.NormEps, "output_norm_rc");
                hidden = b.Concat(1, first, Flip(b, normedP, reversedRows, channels));
                // C(h₂) = C(F(normedP)) = R(normedP); its logits read the complemented vocabulary rows.
                var reverseLogits = b.MatMul(Rows(b, normedP, reversedRows), table);
                logits = b.Add(b.MatMul(first, table), b.Emit1("GatherAxis", [reverseLogits, complement!], Attributes.From(("axis", 1L))), "mlm_logits");
            }
            else
            {
                hidden = b.RmsNorm(x[0], b.Weight("output_norm.weight"), p.NormEps, "output_norm");
                logits = b.MatMul(hidden, table, "mlm_logits");
            }

            b.Output(WellKnown.TokenFeaturesOutput, b.Concat(1, logits, hidden));
        }

        return b.Build();
    }

    // x + BiMamba(rmsnorm(x)).
    private static Value Block(GraphBuilder b, Mamba1Layer mamba, CaduceusParameters p, string prefix, Value x, (Value Conv, Value Scan, Value? ReverseConv, Value? ReverseScan) states,
        Value runs, Value reversedRows)
    {
        var h = b.RmsNorm(x, b.Weight(prefix + "input_norm.weight"), p.NormEps);
        string inProjection = prefix + "ssm.in.weight";
        string outProjection = prefix + "ssm.out.weight";
        var y = mamba.BuildPacked(b, h, prefix + "ssm.", inProjection, outProjection, states.Conv, states.Scan, runs);
        if (p.Bidirectional)
        {
            var reverse = Rows(b, mamba.BuildPacked(b, Rows(b, h, reversedRows), prefix + "ssm_rev.", inProjection, outProjection, states.ReverseConv!, states.ReverseScan!, runs),
                reversedRows);
            y = p.MultiplyDirections ? b.Mul(y, reverse) : b.Add(y, reverse);
        }

        return b.Add(x, y);
    }

    // Each packed sequence's rows in reverse order.
    private static Value Rows(GraphBuilder b, Value x, Value reversedRows) => b.Emit1("GatherAxis", [x, reversedRows], Attributes.From(("axis", 0L)));

    // The channels in reverse order.
    private static Value Channels(GraphBuilder b, Value x, Value channels) => b.Emit1("GatherAxis", [x, channels], Attributes.From(("axis", 1L)));

    // Rows and channels reversed (RCPS' flip of the reverse-complement half).
    private static Value Flip(GraphBuilder b, Value x, Value reversedRows, Value channels) => Channels(b, Rows(b, x, reversedRows), channels);
}
