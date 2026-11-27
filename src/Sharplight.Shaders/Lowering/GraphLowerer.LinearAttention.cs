using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// The batched LinearAttention recurrence (linear, gated, delta and gated delta rules) with its state passed in and out.
public sealed partial class GraphLowerer
{
    /// <summary>
    /// LinearAttention (see <c>StandardOps.LinearAttention</c>). Every column m of a key/value head's [Dk, Dv] state evolves on its own:
    /// the decay scales the column, the delta rule's retrieval Sᵀk and the update k ⊗ v' touch only column m, and output column m of
    /// every query head reading that state is Sᵀq over it. So one thread per (batch, key/value head, value column) walks the tokens,
    /// keeping its column in the state output.
    /// </summary>
    private void LowerLinearAttention(Node n)
    {
        var a = n.Attributes;
        var q = AsDenseF32(Ref(n.Inputs[0]), "linear-attention-q");
        var k = AsDenseF32(Ref(n.Inputs[1]), "linear-attention-k");
        var v = AsDenseF32(Ref(n.Inputs[2]), "linear-attention-v");
        var ins = new List<TensorRef> { q, k, v };
        int next = 3;
        (string Name, long Width)? Optional(string flag)
        {
            if (!a.Get(flag, false))
            {
                return null;
            }

            var r = AsDenseF32(Ref(n.Inputs[next++]), "linear-attention-" + flag);
            ins.Add(r);
            return ($"p.in{ins.Count - 1}", r.Rank == 3 ? r.Shape[2] : 0);
        }

        string? state = Optional("state")?.Name;
        var decayInput = Optional("gated");
        var betaInput = Optional("delta");
        string? decay = decayInput?.Name;
        string? beta = betaInput?.Name;
        long decayWidth = decayInput?.Width ?? 0;
        long betaWidth = betaInput?.Width ?? 0;
        var y = Produce(n.Outputs[0]);
        var stateOut = Produce(n.Outputs[1]);
        long qHeads = a.Get<long>("q_heads");
        long kvHeads = a.Get<long>("kv_heads");
        long dk = k.Shape[2] / kvHeads;
        long dv = v.Shape[2] / kvHeads;
        long tokens = q.Shape[1];
        long group = qHeads / kvHeads;
        bool perDimDecay = decayWidth == kvHeads * dk;
        if (beta is not null && (betaWidth == 1 || betaWidth == kvHeads) && (decay is null || decayWidth == kvHeads) && qHeads == kvHeads && tokens >= Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows)
            && ChunkedDeltaPlan(dk, dv) is { } plan)
        {
            EmitChunkedLinearAttention(n, plan, ins, state is not null, decay is not null, betaWidth, y, stateOut);
            return;
        }

        string decayFactor = perDimDecay ? $"exp({decay}[tok * {decayWidth}u + h * {dk}u + i])" : "f";
        string body = $$"""
              uint b = d0, h = d1, m = d2;
              uint sb = (b * {{kvHeads}}u + h) * {{dk * dv}}u + m;
              for (uint i = 0; i < {{dk}}u; i++) { p.out1[sb + i * {{dv}}u] = {{(state is null ? "0.0" : $"{state}[sb + i * {dv}u]")}}; }
              for (uint t = 0; t < {{tokens}}u; t++) {
                uint tok = b * {{tokens}}u + t;
                uint kb = tok * {{k.Shape[2]}}u + h * {{dk}}u;
                float u = p.in2[tok * {{v.Shape[2]}}u + h * {{dv}}u + m];
            {{(decay is not null && !perDimDecay ? $"    float f = exp({decay}[tok * {decayWidth}u + h]);" : "")}}
            {{(decay is not null || beta is not null ? $$"""
                float r = 0.0;
                for (uint i = 0; i < {{dk}}u; i++) {
                  float s = p.out1[sb + i * {{dv}}u]{{(decay is null ? "" : $" * {decayFactor}")}};
                  p.out1[sb + i * {{dv}}u] = s;
                  r += s * p.in1[kb + i];
                }
            """ : "")}}
            {{(beta is null ? "" : $"    u = {beta}[tok * {betaWidth}u + {(betaWidth == 1 ? "0u" : "h")}] * (u - r);")}}
                for (uint i = 0; i < {{dk}}u; i++) { p.out1[sb + i * {{dv}}u] += p.in1[kb + i] * u; }
                for (uint g = 0; g < {{group}}u; g++) {
                  uint head = h * {{group}}u + g;
                  uint qb = tok * {{q.Shape[2]}}u + head * {{dk}}u;
                  float acc = 0.0;
                  for (uint i = 0; i < {{dk}}u; i++) { acc += p.in0[qb + i] * p.out1[sb + i * {{dv}}u]; }
                  p.out0[tok * {{qHeads * dv}}u + head * {{dv}}u + m] = {{F(a.Get("scale", 1f))}} * acc;
                }
              }
            """;
        EmitGen("linear_attention", [n], [q.Shape[0], kvHeads, dv], q.Symbol, ins, [y, stateOut], body, outsAreReads: true);
    }

    /// <summary>
    /// The delta and gated delta rules of LinearAttention with one query head per key/value head and a decay per head (or none)
    /// on the chunked delta-rule kernels (<c>chunked.slang</c>), for sequences of at least <c>SHARPLIGHT_DELTA_CHUNK_MIN</c> tokens.
    /// The N sequences of T tokens become the runs of the multi-sequence form (run b: slot b, rows [b·T, (b + 1)·T), fresh
    /// without a past state); the [N, H, Dk, Dv] states are transposed into a [N, H, Dv, Dk] scratch state before and back after.
    /// Without a decay g is one zero for every row and head (G_TS = G_HS = 0); beta [N, T, 1] has head stride 0.
    /// </summary>
    private void EmitChunkedLinearAttention(Node n, DeltaChunkPlan plan, List<TensorRef> ins, bool hasState, bool gated, long betaWidth,
        TensorRef y, TensorRef stateOut)
    {
        var a = n.Attributes;
        TensorRef q = ins[0], k = ins[1], v = ins[2];
        long heads = a.Get<long>("kv_heads");
        long dk = k.Shape[2] / heads;
        long dv = v.Shape[2] / heads;
        long tokens = q.Shape[1];
        long batch = q.Shape[0];
        string? symbol = q.Symbol;
        string name = n.Outputs[0].Name;
        TensorRef Rows3(TensorRef r, long d) => r with { Shape = [batch * tokens, heads, d], Strides = [heads * d, d, 1] };
        var q3 = Rows3(q, dk);
        var k3 = Rows3(k, dk);
        var v3 = Rows3(v, dv);
        var o3 = Rows3(y, dv);
        int next = hasState ? 4 : 3;
        TensorRef g;
        if (gated)
        {
            g = ins[next++] with { Shape = [batch * tokens, heads], Strides = [heads, 1] };
        }
        else
        {
            g = ConstTable($"linear-attention-zero-decay {name}", [0]) with { Type = DataType.F32 };
        }

        var b0 = ins[next];
        var beta = b0 with { Shape = [batch * tokens, betaWidth], Strides = [betaWidth, 1] };

        // Runs [N, 4]: slot, first row, row count, first position (0 = fresh state).
        var words = new uint[batch * 4];
        for (long b = 0; b < batch; b++)
        {
            words[b * 4] = (uint)b;
            words[b * 4 + 1] = (uint)(b * tokens);
            words[b * 4 + 2] = (uint)tokens;
            words[b * 4 + 3] = hasState ? 1u : 0u;
        }

        var runs = ConstTable($"linear-attention-runs {name}", words) with { Type = DataType.I32, Shape = [batch, 4], Strides = [4, 1], Symbol = symbol };
        long stateElements = batch * heads * dv * dk;
        var stateBuffer = NewBuffer(BufferKind.Activations, $"linear-attention-state {name}", stateElements * 4);
        var st = new TensorRef(stateBuffer, 0, DataType.F32, [batch, heads, dv, dk], TensorRef.DenseStrides([batch, heads, dv, dk]), symbol);
        long[] stateShape = [batch, heads, dk, dv];
        // Element (b, h, i, m) of the [N, H, Dk, Dv] state is S^T(i, m) of the scratch state at ((b·H + h)·Dv + m)·Dk + i.
        string scratchIndex = $"((d0 * {heads}u + d1) * {dv}u + d3) * {dk}u + d2";
        if (hasState)
        {
            EmitGen("linear_attention_state_in", [n], stateShape, symbol, [ins[3]], [st], $"  p.out0[{scratchIndex}] = p.in0[idx];");
        }

        var common = Macros([("HK", heads), ("HV", heads), ("DK", dk), ("DV", dv),
            ("QS0", q3.Strides[0]), ("QS1", q3.Strides[1]), ("KS0", k3.Strides[0]), ("KS1", k3.Strides[1]), ("VS0", v3.Strides[0]), ("VS1", v3.Strides[1]),
            ("SCALE", a.Get("scale", 1f)), ("NORM_Q", false), ("EPS_Q", 0f), ("NORM_K", false), ("EPS_K", 0f),
            ("GROUPED_HEADS", false), ("MULTI_SEQ", true), ("CHANNEL_DECAY", false), ("ADDITIVE", false),
            ("G_TS", gated ? heads : 0), ("G_HS", gated ? 1 : 0), ("B_TS", betaWidth), ("B_HS", betaWidth == 1 ? 0 : 1), ("STATE_FMT", 0)]);
        EmitChunkedDeltaRule([n], plan, common, (int)Math.Min(tokens, int.MaxValue), q3, k3, v3, g, beta, st, o3, runs, null, tokens, tokens);
        EmitGen("linear_attention_state_out", [n], stateShape, symbol, [st], [stateOut], $"  p.out0[idx] = p.in0[{scratchIndex}];");
    }
}
