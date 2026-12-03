using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// The batched LinearAttention recurrence (linear, gated, delta and gated delta rules) with its state passed in and out.
internal sealed partial class GraphLowerer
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
        if ((beta is null || betaWidth == 1 || betaWidth == kvHeads) && (decay is null || decayWidth == kvHeads) && qHeads % kvHeads == 0
            && tokens >= Math.Max(1, DiagnosticSwitches.DeltaChunkMinRows) && ChunkedDeltaPlan(dk, dv, values: n.Inputs[2]) is { } plan)
        {
            EmitChunkedLinearAttention(n, plan, ins, state is not null, decay is not null, beta is not null, betaWidth, y, stateOut);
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
    /// LinearAttention with a decay per key/value head (or none) on the chunked delta-rule kernels (<c>chunked.slang</c>), for
    /// sequences of at least <c>SHARPLIGHT_DELTA_CHUNK_MIN</c> tokens: the delta and gated delta rules as the gated delta rule, the
    /// linear and gated rules with <c>NO_DELTA</c> (U = V, no solve; beta unused). The N sequences of T tokens become the runs of
    /// the multi-sequence form (run b: slot b, rows [b·T, (b + 1)·T), fresh without a past state); the [N, Hkv, Dk, Dv] states
    /// are transposed into a [N, H, Dv, Dk] scratch state before and back after. Grouped query heads (H = q_heads = r·kv_heads)
    /// run as H virtual heads (<c>KV_REP</c> r) that read the k / v / g / beta of their key/value head h / r: each key/value head's
    /// state is carried r times (identically; the past state is copied into every copy and the first copy is written back).
    /// What depends only on the key/value head is computed once per key/value head (<c>KV_SHARED</c>, #277): its k planes, G, the
    /// solve and Tb, with one prep workgroup per key/value head writing the P planes of its r query heads; the state pass stays per
    /// virtual head, which keeps r times the workgroups of the latency-bound sequential pass.
    /// Without a decay g is one zero for every row and head (G_TS = G_HS = 0); beta [N, T, 1] has head stride 0.
    /// </summary>
    private void EmitChunkedLinearAttention(Node n, DeltaChunkPlan plan, List<TensorRef> ins, bool hasState, bool gated, bool delta,
        long betaWidth, TensorRef y, TensorRef stateOut)
    {
        var a = n.Attributes;
        TensorRef q = ins[0], k = ins[1], v = ins[2];
        long kvHeads = a.Get<long>("kv_heads");
        long heads = a.Get<long>("q_heads");
        long rep = heads / kvHeads;
        long dk = k.Shape[2] / kvHeads;
        long dv = v.Shape[2] / kvHeads;
        long tokens = q.Shape[1];
        long batch = q.Shape[0];
        string? symbol = q.Symbol;
        string name = n.Outputs[0].Name;
        TensorRef Rows3(TensorRef r, long h, long d) => r with { Shape = [batch * tokens, h, d], Strides = [h * d, d, 1] };
        var q3 = Rows3(q, heads, dk);
        var k3 = Rows3(k, kvHeads, dk);
        var v3 = Rows3(v, kvHeads, dv);
        var o3 = Rows3(y, heads, dv);
        int next = hasState ? 4 : 3;
        TensorRef g;
        if (gated)
        {
            g = ins[next++] with { Shape = [batch * tokens, kvHeads], Strides = [kvHeads, 1] };
        }
        else
        {
            g = ConstTable($"linear-attention-zero-decay {name}", [0]) with { Type = DataType.F32 };
        }

        // NO_DELTA does not read beta: g stands in for the pointer.
        var beta = delta ? ins[next] with { Shape = [batch * tokens, betaWidth], Strides = [betaWidth, 1] } : g;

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
        long[] stateShape = [batch, kvHeads, dk, dv];
        // Element (b, h, i, m) of the [N, Hkv, Dk, Dv] state is S^T(i, m) of virtual head h·r + c of the scratch state, at
        // ((b·H + h·r + c)·Dv + m)·Dk + i (copy c = 0 is read back).
        string ScratchIndex(string copy) => $"((d0 * {heads}u + d1 * {rep}u + {copy}) * {dv}u + d3) * {dk}u + d2";
        if (hasState)
        {
            EmitGen("linear_attention_state_in", [n], stateShape, symbol, [ins[3]], [st],
                $"  float s = p.in0[idx];\n  for (uint c = 0; c < {rep}u; c++) {{ p.out0[{ScratchIndex("c")}] = s; }}");
        }

        bool shared = rep > 1 && DiagnosticSwitches.DeltaChunkKvShared;
        var common = Macros([("HK", heads), ("HV", heads), ("KV_REP", rep), ("KV_SHARED", shared), ("NO_DELTA", !delta), ("DK", dk), ("DV", dv),
            ("QS0", q3.Strides[0]), ("QS1", q3.Strides[1]), ("KS0", k3.Strides[0]), ("KS1", k3.Strides[1]), ("VS0", v3.Strides[0]), ("VS1", v3.Strides[1]),
            ("SCALE", a.Get("scale", 1f)), ("NORM_Q", false), ("EPS_Q", 0f), ("NORM_K", false), ("EPS_K", 0f),
            ("GROUPED_HEADS", false), ("MULTI_SEQ", true), ("CHANNEL_DECAY", false), ("ADDITIVE", false),
            ("G_TS", gated ? kvHeads : 0), ("G_HS", gated ? 1 : 0), ("B_TS", delta ? betaWidth : 0), ("B_HS", delta && betaWidth != 1 ? 1 : 0), ("STATE_FMT", 0)]);
        EmitChunkedDeltaRule([n], plan, common, (int)Math.Min(tokens, int.MaxValue), q3, k3, v3, g, beta, st, o3, runs, null, tokens, tokens,
            valueHeads: heads, prepGroup: shared ? rep : 1);
        EmitGen("linear_attention_state_out", [n], stateShape, symbol, [st], [stateOut], $"  p.out0[idx] = p.in0[{ScratchIndex("0u")}];");
    }
}
